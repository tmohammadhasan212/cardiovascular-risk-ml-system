# Phase 1: Multi-center data foundation

Status: implemented and locally validated. See [validation results](phase_01_validation.md)
for baseline checks, data counts, and actual reference scores.

## Scope and source

Address the small single-center sample with four official processed UCI Heart
Disease cohorts: Cleveland (303), Hungarian (294), Switzerland (123), and VA Long
Beach (200), totaling 920 raw records. These are historical diagnostic cohorts;
the label describes angiographic disease presence, not future cardiovascular risk.

Source: [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease).
Citation: Janosi, Steinbrunn, Pfisterer & Detrano (1989),
[DOI 10.24432/C52P4X](https://doi.org/10.24432/C52P4X), CC BY 4.0.
The source archive and selected members are pinned by SHA-256 in
`data/dataset_manifest.json`. A changed download fails verification and requires
explicit review and a manifest update. Downloads extract only the four named
processed files. The manifest documents observed bytes, not a publisher signature.

## Reproduce

Run from the repository root using Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.data.download
.venv/bin/python -m src.data.prepare
.venv/bin/python -m src.models.multicenter
.venv/bin/python -m pytest tests/
```

An existing official ZIP can be supplied with `src.data.download --archive PATH`.
Verified cached files work offline. `requirements-phase1.lock.txt` records the
exact environment used for this run; use it instead of `requirements.txt` to
recreate that environment (wheels may differ by platform).

Outputs:

- `data/processed/heart_disease_multicenter.csv`: eligible, unimputed cohort.
- `data/processed/splits.json`: deterministic combined and held-out-site record IDs.
- `data/reports/data_quality.json`: per-site missingness, classes, distribution
  summaries, outlier flags, cell changes and excluded record IDs.
- `data/reports/data_quality.md`: readable generated audit summary.
- `data/reports/multicenter_reference.json`: fixed logistic-regression reference
  results and individual test probabilities, with dependency and data provenance.

## Schema and quality decisions

Preserve the source's 13 feature encodings: chest pain `cp=1..4`, slope `1..3`,
`thal=3/6/7`, restecg `0/1/2`, ca `0..3`, and binary sex/fbs/exang. The original
README data dictionary previously used different codes; these files use UCI
codes, with no inferred recoding based on observed subsets.

Keep original stage `num=0..4`; validate it before deriving `target=(num>0)`.
Reject missing, fractional, nonnumeric, infinite, or out-of-domain targets.
Question marks are missing; unexpected feature tokens fail ingestion. Invalid
categorical domains, non-finite values, nonpositive age/BP/cholesterol/heart rate,
and fractional ages or ages above 120 are masked as missing and logged per cell.
Zero cholesterol is treated as an unavailable measurement, an explicit analysis
assumption rather than a documented UCI missing-value code. Negative `oldpeak`
values remain; no automatic deletion based on IQR flags or observed cohort ranges.
Raw source files remain unchanged. Sensitivity to missing-value rules and feature
availability should be examined in later modeling work.

`site`, `record_id`, `source_file`, `source_row`, and `num` are metadata, never
model inputs. Each original record can be located by its source file and 1-based
line number. Original source stages remain available in the processed cohort.

## Duplicates and evaluation protocol

Use exact equality across all 13 cleaned features, including missingness, as a
conservative overlap proxy. There are no reliable patient identifiers: equality
cannot prove identity, and different vectors cannot prove different patients.

Before partitioning, exclude all records whose identical feature vectors have
conflicting binary labels; retain the first same-label within-site duplicate in
source order. Record every exclusion. Cross-site feature matches are retained in
the eligible cohort so the site-specific test populations remain identifiable.
Combined splitting collapses matches across sites before stratified 80/20 sampling
with seed 42. Each leave-one-site-out fold retains its held-out site's records,
removes matching vectors from training, then deduplicates training across sites.
No exact feature match can cross a new train/test boundary. These deterministic
quality rules inspect the source dataset, including label conflicts, before model
fitting; they are not patient-level de-identification or proof of zero leakage.

No imputation, scaling, data-driven feature selection, tuning, or calibration may
use held-out observations. Preprocessors fit only on training data. Empty training
columns must remain transformable; unknown test categories are ignored by the
encoder. Test centers must not be used for future model selection or calibration.

Reference experiments use one predeclared LogisticRegression (C=1, max_iter=2000,
threshold=0.5, seed 42) with the existing preprocessing. A uses the original
Cleveland 242/61 split; B uses the combined split; C uses four held-out-site folds.
A is a new reference fit, not a reproduction of the original seven-model search.
Report each center separately: differing prevalence and heavy missingness make
pooled scores insufficient. In particular, Switzerland has very few negative
cases, so specificity/AUC estimates are unstable. No statistical superiority or
clinical validity is established by this phase.

## Original version and boundaries

The downloaded folder is a ZIP snapshot without `.git`; there is no original
commit to tag or branch from. `data/reports/original_snapshot.json` records SHA-256
hashes of every supplied project file before edits. The existing Cleveland CSV,
serialized model, metadata, notebooks, and thesis are retained. The old training
CLI preserves the Cleveland reproduction path; multi-center training is selected
explicitly with `--dataset multicenter`. Research outputs remain separate.
Do not describe new data results as the deployed model's performance.
`data/reports/original_project.tar.gz` contains all 60 original files for recovery.

The legacy loading path gains strict target validation but preserves its original
feature encodings and split for valid data. Duplicate handling for new experiments
lives in the multi-center path. This phase adds data infrastructure and fixed
reference experiments. Subsequent nested evaluation, seven-family retuning,
calibration, demographic assessment and API/UI migration are now documented in
the [current report](research_report.md). This phase-specific protocol and its
original results remain historical evidence.
