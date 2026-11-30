# Independent data acquisition: screening and compatibility

> Evidence checkpoint: test counts on this page refer to this study’s saved run.
> See the [current documentation audit](documentation_audit.md) for current status.

This page records the acquisition/audit step. The subsequent
[three-feature exploratory external assessment](shared_features_external_validation.md)
now evaluates the frozen source-trained reduced model on these candidate records;
they are still not pooled into training or submitted to the active 13-feature model.

This step acquires and audits candidate sources without refitting models,
changing the active API, or enlarging the training cohort on paper. The existing
eligible cohort remains **918 records**; active AdaBoost remains fitted on 734
training records and evaluated on 184 combined test records.

## Reproduce

Install the optional workbook reader; the application's original deployment lock
and Docker environment do not change:

```bash
.venv/bin/python -m pip install -r requirements-external-data.txt
.venv/bin/python -m src.data.external --download
.venv/bin/python -m pytest tests/
```

Alternatively install the project's `external-data` extra. Without this optional
reader, `tests/test_external_data.py` is skipped; the existing application suite
still runs. With the reader installed all new candidate-audit tests must pass.

The downloader checks cached files offline, or fetches only the pinned official
UCI ZIPs and verifies SHA-256 for each archive and selected member before writing.
It never extracts arbitrary archive paths. Hashes record the observed official
download, not a publisher's digital signature. The manifest is
`data/external/dataset_manifest.json`.

## Source decisions

| Source | Acquisition | Decision |
| --- | --- | --- |
| UCI Statlog Heart (145) | 270 records, 13 features | Exclude: every feature vector and binary label matches existing Cleveland data. |
| UCI Z-Alizadeh Sani (412) | 303 records, 56 actual workbook columns including outcome | Retain as a source-distinct external candidate; not compatible with the active 13-feature model. |
| UCI extended Z-Alizadeh Sani (411) | Documentation screening only | Do not count the extension as 303 additional independent people; not downloaded or row-matched in this step. |

Statlog source labels 1/2 are explicitly converted to absence=0/presence=1.
The overlap check uses all 13 features, independently verifies target agreement,
and records every matching existing record ID. These source matches are sufficient
to reject this copy as data expansion. They are not a general identity-linkage
algorithm. See the [generated audit](../data/reports/external_data/audit.md) and
its `statlog_overlap.csv` for the actual row-level evidence.

The Z-Alizadeh Sani donor metadata identifies Rajaei Cardiovascular Medical &
Research Center in Tehran, differing from the four existing UCI sites. This
supports **source-distinct provenance**, not proof of patient-level disjointness:
shared patient identifiers are unavailable, and full-schema overlap cannot be
tested. No patient count across sources is certified as a deduplicated union.

## Candidate transformations and boundaries

Retain the original workbook unchanged. The derived candidate CSV stores source
file and actual worksheet row (starting at 2 after the header), a generated
record ID, original label, and binary target. Actual source labels are `Cad` (216)
and `Normal` (87). Source `Sex=Fmale` is an observed spelling and maps explicitly
to female=0; Male maps to 1. Unexpected or missing sex/target codes fail validation.

Only three active features are currently defensible without an unresolved
measurement-context assumption:

- `Age` to `age` (years).
- `Sex` to `sex`, using the explicit source code mapping.
- `FBS` in mg/dL to binary `fbs=(FBS>120)`, matching the original UCI definition.
  The continuous source value is retained separately as `fbs_mg_dl`.

BP has matching mmHg units but the reviewed feature table does not establish its
resting systolic/admission measurement context. It remains `bp_mm_hg`, not
`trestbps`, until that question is resolved from measurement documentation.
Values are validated as finite and positive; age must be integral and <=120.
No data-driven imputation, scaling, feature selection, or model fitting occurs.

The remaining nine active predictors have no accepted source equivalent:
cp, chol, restecg, thalach, exang, oldpeak, slope, ca, and thal. Specifically:

- Resting pulse `PR` is not exercise maximum heart rate.
- LDL, HDL, and triglycerides are not total serum cholesterol.
- A binary ST-depression indicator is not continuous exercise ST depression.
- Separate chest-pain indicators do not establish the mutually exclusive four
  UCI chest-pain classes.
- Outcome Cath, and angiographic vessel/outcome proxies in extended copies,
  must not become predictors of the same angiographic target.

The candidate's UCI target definition uses narrowing **>=50%**. The original UCI
Heart Disease documentation describes absence <50% and presence >50%; treatment
of an exactly 50% boundary cannot be reconciled from these row-level labels.
Keep the labels as released, record this difference, and review it before any
future pooling or external-performance claim.

The workbook has 55 non-outcome columns plus Cath, despite a different feature
count in UCI's prose. Shape checks and the audit use the observed 303x56 file,
not a guessed schema. There are zero missing source cells and no full-row source
duplicates in this pinned file. A short age/sex/fbs match is not a patient ID;
do not delete different-source patients based on that short signature.

## Outputs and next acceptance gate

Raw sources are in `data/external/raw/`; the limited normalized candidate is
`data/external/processed/z_alizadeh_sani_candidate.csv`. The current model's
`data/processed/` files, splits, trained artifacts, and release are untouched.
The report JSON records the screening decisions, source ranges and missingness,
accepted/provisional mappings, and forbidden substitutions.

Validation completed: **79 tests passed**, including 13 candidate-audit tests;
three existing SHAP plotting deprecation warnings remain. A second audit produced
identical hashes for all four generated data/audit outputs. Tests verify that the
active model, metadata, main cohort CSV and main split IDs do not change. Evidence
is in `data/reports/external_data/tests.txt` and `validation.json`.

For direct expansion of the active 13-feature protocol, obtain additional
source-distinct records with compatible measurements and target definitions.
The acquired 303-record candidate currently does not meet that gate. A separate
reduced-feature protocol is another valid research direction: predeclare the
shared predictors and measurement assumptions, tune only on the existing source
training data, and reserve this candidate for external evaluation. Such a model
is a separate research experiment, not validation of the active 13-feature
AdaBoost artifact. The subsequent [age/sex/fbs experiment](shared_features_external_validation.md)
has now been completed under its own protocol. No external model performance
was computed during this acquisition checkpoint.

Do not inflate sample size using copies, repeated rows, the extended version of
the same cohort, or synthetic samples counted as independent real patients.

## Attribution and source documentation

- [UCI Statlog Heart](https://archive.ics.uci.edu/dataset/145/statlog+heart),
  DOI [10.24432/C57303](https://doi.org/10.24432/C57303), CC BY 4.0.
- [UCI Z-Alizadeh Sani](https://archive.ics.uci.edu/dataset/412/z),
  Alizadehsani, Roshanzamir & Sani (2013), DOI
  [10.24432/C5Q31T](https://doi.org/10.24432/C5Q31T), CC BY 4.0.
- [Original study](https://doi.org/10.1016/j.cmpb.2013.03.004), Alizadehsani et al.,
  Computer Methods and Programs in Biomedicine 111(1), 52–61 (2013).
- [UCI donor metadata and acknowledgements](https://github.com/uci-ml-repo/ucimlrepo-data/blob/master/datasets/412.json)
  also requests research use and citation of the 2016 Knowledge-Based Systems
  109, 187–197 paper by Alizadehsani et al., and the 2017 Computer Methods and
  Programs in Biomedicine 141, 19–26 paper by Arabasadi et al. Preserve those
  acknowledgements when publishing research based on this candidate.
- [Published feature-unit table](https://www.mdpi.com/2077-0383/13/10/2868),
  Eyupoglu & Karakuş (2024): source BP units mmHg and FBS units mg/dL. Measurement
  timing equivalence is not inferred from matching units alone.
- [UCI extended cohort documentation](https://archive.ics.uci.edu/dataset/411/extention+of+z+alizadeh+sani+dataset):
  metadata screening only.
