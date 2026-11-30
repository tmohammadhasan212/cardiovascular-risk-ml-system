# Documentation reconciliation after research weaknesses 1–10

Historical reconciliation checkpoint reviewed on 2026-11-29.
For the final 2.3.0 state and current test counts see [handover](final_handover.md). The current scientific account is
[research_report.md](research_report.md); study-specific reports retain their
original populations, model procedures and evidence checkpoints. Addressing a
missing analysis does not mean the model's accuracy increased or every scientific
limitation disappeared.

## Population and metric reference

| Quantity | Verified value | Meaning |
| --- | ---: | --- |
| Raw UCI records | 920 | Four source centers before the pinned quality policy |
| Eligible UCI records | 918 | Not 918 independent newly collected patients |
| Fixed training records | 734 | Reused by source-only nested studies |
| Historical holdout records | 184 | Previously evaluated, not pristine validation |
| Active-release holdout accuracy | 0.8315 | AdaBoost `multicenter-app-1`; 153/184 correct |
| Active-release holdout ROC-AUC | 0.9099 | Historical full-input release benchmark |
| Active-release TN / FP / FN / TP | 64 / 18 / 13 / 89 | Same 184-row benchmark |
| Repeated selected-procedure AUC, mixture / excluded center | 0.8722 / 0.7888 | Means over three repeats, not live-model external metrics |
| Repeated selected-procedure balanced accuracy | 0.8004 / 0.7233 | Same repeated procedure and design order |
| Single-seed selected full13 AUC, mixture / excluded center | 0.8701 / 0.7852 | Matched baseline for weaknesses 8–10 |
| Single-seed selected full13 balanced accuracy | 0.8069 / 0.7201 | Different summary from the three-repeat evaluation |
| Historical documentation-audit test suite | 260 passed, 6 warnings | Documentation-audit checkpoint on application 2.2.0; study counts are historical |

The 303-row original Cleveland artifact overlaps the expanded source cohort.
The separate 303-row external cohort was evaluated only with age/sex/fbs; it is
not pooled with training and does not validate the live 13-input model. The
original Cleveland accuracy 0.885246/AUC 0.962121 concerns a different 61-row
test population, so comparing it directly with the 184-row release benchmark
does not measure improvement or deterioration. Prediction rows and repeat folds
must never be counted as additional people.

## Ten-study reconciliation

| Weakness | Recorded outcome and remaining limit | Detailed evidence |
| --- | --- | --- |
| 1 — limited data/generalization | Four-center ingestion and bounded error-reduction studies delivered. The eligible cohort remains 918. Further same-data tuning was paused after unsuccessful gates; compatible fresh validation is still needed. | [Data upgrade](phase_01_validation.md), [external assessment](shared_features_external_validation.md), [stopping review](native_missingness_and_stopping.md) |
| 2 — evaluation | 27 nested outer evaluations on 734 source cases; selected-procedure results above are repeated historical estimates. | [Evaluation](evaluation_review.md) |
| 3 — model comparison | Seven families share four configurations and identical folds; paired results do not establish universal superiority or equal optimization adequacy. | [Comparison](model_comparison_review.md) |
| 4 — uncertainty/statistics | 2,000 conditional case resamples and 84 Holm-family tests; six adjusted source-mixture AUC findings, no new-center winner. | [Statistics](statistical_review.md) |
| 5 — task definition | Recorded `num>0` disease-presence classification; no future-event horizon, diagnosis or validated screening claim. | [Task definition](problem_definition.md) |
| 6 — calibration/thresholds | Fixed Sigmoid improves observed score losses, but the inner-selected procedure fails the excluded-center log-loss safeguard (0.5923 to 0.7219). The served score remains uncalibrated. | [Calibration](calibration_review.md) |
| 7 — explanations | 32 balanced audit cases, 320 explanations, maximum reconstruction residual 1.11e-16; strict deterministic runtime checks. This panel differs from the release's 32-case training summary. | [Explanation audit](explanation_review.md) |
| 8 — engineered features | Joint selection changes balanced accuracy 0.8069 to 0.8097 in mixture and 0.7201 to 0.6962 for excluded centers; the adoption gate fails. | [Feature study](feature_engineering_review.md) |
| 9 — demographics | 734 cases represented by 2,936 design/stage rows; group denominators and conditional intervals expose disparities. Fairness is not certified. | [Demographic assessment](fairness_review.md) |
| 10 — diagnostic inputs | Basic6 mixture balanced accuracy/AUC 0.7729/0.8358 versus full13 0.8069/0.8701; overall candidacy gate fails. The API still requires all 13 measurements. | [Input study](diagnostic_feature_review.md) |

## Corrections made

- Updated old phase/migration/training descriptions that still called completed
  investigations future work, while retaining their historical run results.
- Marked study-specific test and protected-file counts as evidence checkpoints;
  66/136/166/211/228/243 were not silently relabelled as today's suite size.
- Reconciled the migration's old variable-SHAP wording with the deterministic
  seeded runtime introduced by weakness 7.
- Corrected README/architecture descriptions of Docker storage: the bundled
  configuration uses SQLite, with optional history and operator authorization.
  Database initialization and saves are conditional.
- Linked current result summaries to their exact populations and averaging
  schemes; the three-repeat and single-seed results are intentionally distinct.

No discrepancy was found in the explicitly checked current metric-table cells
or in the eleven reproduced generated reports. Their published scientific
numbers therefore remain unchanged. Frozen CSV/JSON results, figures, model
weights and original thesis artifacts retain their bytes.

## Reproduce the consistency checks

```bash
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.audit_documentation
```

[Machine-readable evidence](../data/reports/documentation_audit_v1/validation.json)
records the checked table rows, reproduced reports/CSV counts, document hashes
and 469 preserved historical files. Formatting and aggregation run in a temporary
directory. No model training, new prediction, holdout/external scoring or history
database access occurs. This is a documentation consistency audit, not a new
full scientific reproduction of all model fits or bootstrap calculations.

The original Word thesis, original specification and archived narratives remain
clearly labelled historical sources. They must not be submitted as the current
multi-center scientific report. See [thesis artifact status](../thesis/README.md).

Docker build/default-demo runtime evidence is in
[docker_runtime.json](../data/reports/privacy_security_v1/docker_runtime.json).
Operator-mode persistence and Compose volume permissions remain untested inside
a container; API/in-memory tests do not establish those deployment checks.
