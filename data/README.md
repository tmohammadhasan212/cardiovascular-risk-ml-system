# Data dictionary — historical heart-disease classification

The current task is `uci-heart-presence-v1`: classify the disease-presence label
recorded in the [UCI Heart Disease data](https://archive.ics.uci.edu/dataset/45/heart+disease).
`num = 0` maps to 0; `num` in 1–4 maps to 1. No future-event horizon exists in
this target. These are historical diagnostic cohorts, not a prospective risk
registry. The [original dictionary](../docs/archive/data_dictionary_original.md)
is retained as historical documentation.

## Populations and provenance

| Population | Records | Role |
| --- | ---: | --- |
| Four official UCI source cohorts | 920 raw | Pinned raw ingestion |
| Eligible combined source cohort | 918 | Harmonization and exact-duplicate policy |
| Fixed source training partition | 734 | Selection and repeated nested studies |
| Fixed source holdout | 184 | Previously evaluated, reused historical benchmark |
| Original Cleveland CSV | 303 | Preserved overlapping historical artifact |
| Z-Alizadeh Sani external source | 303 | Separate, different schema; three-feature experiment only |

Statlog's 270 rows overlap existing source data and are not added as new people.
Repeated folds/predictions do not increase sample size. Patient identifiers are
unavailable; exact-feature matching does not prove patient independence.
See [quality report](reports/data_quality.md), [source protocol](../docs/phase_01_data_upgrade.md)
and [external acquisition audit](../docs/external_data_acquisition.md).

## Current 13-predictor input contract

| Field | Meaning / UCI encoding |
| --- | --- |
| age | Age in years |
| sex | 0 female, 1 male |
| cp | 1 typical angina, 2 atypical angina, 3 non-anginal pain, 4 asymptomatic |
| trestbps | Resting blood pressure, mm Hg |
| chol | Serum cholesterol, mg/dl |
| fbs | Fasting blood sugar >120 mg/dl: 1 true, 0 false |
| restecg | 0 normal, 1 ST-T abnormality, 2 ventricular hypertrophy |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina: 1 yes, 0 no |
| oldpeak | Exercise-related ST depression relative to rest; negative values supported |
| slope | 1 upsloping, 2 flat, 3 downsloping |
| ca | Number of major vessels colored by fluoroscopy, 0–3 |
| thal | Thallium stress-test finding: 3 normal, 6 fixed defect, 7 reversible defect |

These include diagnostic-test findings, limiting claims about pre-test screening.
Thallium-test codes do not describe thalassemia. Source, row ID and target are
excluded from predictors. Check the [API guide](../docs/api.md) for enforced
input bounds; bounds are software constraints, not clinical recommendations.

## Missingness, artifacts and application

The research path audits invalid/missing values and source differences. Training
imputation/encoding/scaling is fitted within the relevant training fold only.
Unknown measurements cannot be encoded as zero in the application: the current
persistence/API contract requires all 13 explicit finite measurements and
`input_schema_version: uci-heart-v1`. Do not submit old Cleveland UI codes.

The deployed release is `models/deployed/multicenter-app-1/`; original Cleveland
artifacts are historical. The live migration is complete, with unchanged original
history values and explicit unverified legacy records. See [migration](../docs/application_migration.md).
Model scores are uncalibrated positive-class outputs, displayed separately from
native classes. Score bands are conventions, not future cardiovascular-risk tiers.

Dataset provenance, checksums, access and licensing notes are recorded in the
source/acquisition protocols. UCI identifies the Heart Disease dataset license
as CC BY 4.0. The repository's MIT software license does not replace dataset terms.

## Dataset citation

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989).
*Heart Disease* [Dataset]. UCI Machine Learning Repository.
[DOI: 10.24432/C52P4X](https://doi.org/10.24432/C52P4X).
UCI lists creators Andras Janosi, William Steinbrunn, Matthias Pfisterer and
Robert Detrano, and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Citation and licence checked against the [source page](https://archive.ics.uci.edu/dataset/45/heart+disease)
on 2026-12-01. The software's MIT licence does not replace these attribution terms.
