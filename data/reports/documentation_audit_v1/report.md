# Documentation audit — research weaknesses 1–10

Date: 2026-11-29. Outcome: checked numerical tables agree with saved evidence;
stale completion/runtime descriptions were corrected.

## Verification

- 216 numeric cells across 58 explicitly selected current-document table rows
  match their CSV/JSON sources, including the integrated report's separate
  repeated-procedure and historical-release metrics.
- Eleven generated Markdown reports reproduce byte-for-byte in a temporary
  directory. Forty-two associated CSV tables reproduce within 1e-12 numerical
  tolerance. Calibration/feature reports use saved fold metrics/predictions;
  demographic report regeneration does not rerun its resampling experiment.
- All 469 files protected by the latest diagnostic-input protocol retain their
  recorded SHA-256 values, including the original Word thesis. No protected
  research output was rewritten to make a check pass.
- The complete application suite passed again: **260 passed, 6 warnings**.
  See `tests.txt`. Local links in current root/data/docs guides were checked.
- No new research model fit, deployment selection, holdout/external inference,
  user-history read or database migration was performed by this audit.

## Findings and corrections

| Finding | Resolution |
| --- | --- |
| Older data/training/migration pages still described completed calibration/statistics/missingness/demographic investigations as future work | Historical phase results retained; current completion and remaining scientific limits linked explicitly |
| Study-specific test counts could be mistaken for today's full suite | Added checkpoint notices and a current 260-test reference; original run logs/counts preserved |
| Migration page said repeated SHAP calls could vary despite weakness-7 deterministic runtime | Documented fixed reference/mask seeds, RNG restoration and sensitivity to deliberate configuration changes |
| README claimed PostgreSQL was supplied in Docker; architecture implied unconditional history initialization/writes | Corrected to bundled SQLite, conditional initialization and explicit authorized opt-in storage |
| Task-definition guide described application 2.1.0 as current | Distinguished the 2.1.0 semantic migration from current 2.2.0 privacy behavior |
| External acquisition guide still proposed the now-completed three-feature assessment | Linked the subsequent separate experiment without attributing its performance to the 13-input release |
| Different evaluation summaries could appear contradictory | Added a population/procedure crosswalk for 920/918/734/184 counts, repeated vs single-seed results and historical holdout metrics |

No incorrect predictive metric was found in the explicitly tested current table
cells or reproduced generated reports. No percentage of “weakness resolved” is
invented: workflow delivery, failed adoption gates and unresolved scientific
limitations remain distinct outcomes.

## Historical artifacts

The Word thesis, original specification, original outline/dictionary/methodology
archives, old figures and original Cleveland metadata remain historical evidence.
Their original numbers are not presented as current multi-center results.
`historical_word.json` records a read-only text/table inventory and preserved
hash; no new Word document or visual-layout approval is claimed.

See `validation.json` for checked table rows, report reproduction details and
the inventory of reviewed Markdown hashes. The human-readable current result
index is [documentation_audit.md](../../../docs/documentation_audit.md).

Reproduce: `MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m src.audit_documentation`.
