# Diagnostic-input availability — paired nested comparison

Basic6 descriptive candidacy gate: **failed**. No screening validation or active-model replacement.

| Design | Stage | Accuracy | Balanced accuracy | Recall | Specificity | AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| held_out_site | fixed/basic_6 | 0.7562 | 0.7040 | 0.8140 | 0.5941 | 0.7752 |
| held_out_site | fixed/exercise_11 | 0.7618 | 0.7306 | 0.8285 | 0.6326 | 0.7973 |
| held_out_site | fixed/full_13 | 0.7490 | 0.7303 | 0.8162 | 0.6445 | 0.7863 |
| held_out_site | fixed/resting_ecg_7 | 0.7562 | 0.7040 | 0.8140 | 0.5941 | 0.7752 |
| held_out_site | selected/basic_6 | 0.7207 | 0.7102 | 0.8183 | 0.6022 | 0.7737 |
| held_out_site | selected/exercise_11 | 0.7357 | 0.7008 | 0.8299 | 0.5717 | 0.7959 |
| held_out_site | selected/full_13 | 0.7237 | 0.7201 | 0.8165 | 0.6237 | 0.7852 |
| held_out_site | selected/resting_ecg_7 | 0.7364 | 0.7009 | 0.8627 | 0.5391 | 0.7737 |
| stratified_split | fixed/basic_6 | 0.7712 | 0.7655 | 0.8203 | 0.7107 | 0.8342 |
| stratified_split | fixed/exercise_11 | 0.7984 | 0.7935 | 0.8399 | 0.7471 | 0.8695 |
| stratified_split | fixed/full_13 | 0.8038 | 0.7995 | 0.8398 | 0.7593 | 0.8742 |
| stratified_split | fixed/resting_ecg_7 | 0.7753 | 0.7698 | 0.8228 | 0.7167 | 0.8328 |
| stratified_split | selected/basic_6 | 0.7807 | 0.7729 | 0.8474 | 0.6983 | 0.8358 |
| stratified_split | selected/exercise_11 | 0.7998 | 0.7950 | 0.8398 | 0.7502 | 0.8701 |
| stratified_split | selected/full_13 | 0.8134 | 0.8069 | 0.8670 | 0.7469 | 0.8701 |
| stratified_split | selected/resting_ecg_7 | 0.7766 | 0.7686 | 0.8449 | 0.6923 | 0.8358 |

All tiers share the same cases/folds. Full13 is reused from the pinned parent; no outer-table tier winner is promoted. Imputation, missingness, historical research reuse and measurement chronology limit claims.
