# Nested feature-engineering and ablation study

All metrics concern the 734 historical source-training cases; no new holdout/external scoring or deployment replacement.

| Design | Stage | AUC | Balanced accuracy | Accuracy | Brier |
| --- | --- | ---: | ---: | ---: | ---: |
| held_out_site | fixed/all_engineered | 0.7820 | 0.7274 | 0.7523 | 0.1993 |
| held_out_site | fixed/raw | 0.7863 | 0.7303 | 0.7490 | 0.2013 |
| held_out_site | fixed/without_age_risk_flag | 0.7820 | 0.7274 | 0.7523 | 0.1993 |
| held_out_site | fixed/without_bp_chol_product | 0.7842 | 0.7438 | 0.7470 | 0.2009 |
| held_out_site | fixed/without_exang_oldpeak_interaction | 0.7804 | 0.7258 | 0.7518 | 0.1998 |
| held_out_site | fixed/without_hr_max_ratio | 0.7822 | 0.7274 | 0.7553 | 0.1987 |
| held_out_site | joint_selected | 0.7812 | 0.6962 | 0.7061 | 0.1928 |
| held_out_site | selected/all_engineered | 0.7778 | 0.6950 | 0.7007 | 0.1997 |
| held_out_site | selected/raw | 0.7852 | 0.7201 | 0.7237 | 0.1892 |
| held_out_site | selected/without_age_risk_flag | 0.7789 | 0.7119 | 0.7236 | 0.1952 |
| held_out_site | selected/without_bp_chol_product | 0.7846 | 0.6978 | 0.7025 | 0.1940 |
| held_out_site | selected/without_exang_oldpeak_interaction | 0.7838 | 0.7144 | 0.7277 | 0.1942 |
| held_out_site | selected/without_hr_max_ratio | 0.7825 | 0.7169 | 0.7335 | 0.1916 |
| stratified_split | fixed/all_engineered | 0.8751 | 0.8023 | 0.8065 | 0.1746 |
| stratified_split | fixed/raw | 0.8742 | 0.7995 | 0.8038 | 0.1743 |
| stratified_split | fixed/without_age_risk_flag | 0.8751 | 0.8023 | 0.8065 | 0.1746 |
| stratified_split | fixed/without_bp_chol_product | 0.8726 | 0.7995 | 0.8038 | 0.1746 |
| stratified_split | fixed/without_exang_oldpeak_interaction | 0.8761 | 0.8023 | 0.8065 | 0.1745 |
| stratified_split | fixed/without_hr_max_ratio | 0.8756 | 0.8008 | 0.8052 | 0.1749 |
| stratified_split | joint_selected | 0.8679 | 0.8097 | 0.8161 | 0.1473 |
| stratified_split | selected/all_engineered | 0.8692 | 0.7998 | 0.8052 | 0.1495 |
| stratified_split | selected/raw | 0.8701 | 0.8069 | 0.8134 | 0.1389 |
| stratified_split | selected/without_age_risk_flag | 0.8682 | 0.8005 | 0.8066 | 0.1475 |
| stratified_split | selected/without_bp_chol_product | 0.8699 | 0.7941 | 0.7998 | 0.1421 |
| stratified_split | selected/without_exang_oldpeak_interaction | 0.8703 | 0.8008 | 0.8066 | 0.1486 |
| stratified_split | selected/without_hr_max_ratio | 0.8695 | 0.7987 | 0.8052 | 0.1476 |

Predeclared joint-selection improvement gate: **failed**.

Selected track retunes/reselects among seven families for each variant; fixed track holds incumbent AdaBoost parameters fixed. Full-minus-ablated differences measure conditional procedure/representation effects, not causal physiology. Joint variant choice uses inner AUC only, not this outer table.
Six variants use identical inner memberships, four frozen configurations per family, native decisions and training-only transformations. Formulas add deterministic representations, not new measurements. Missing derived parents remain missing before fold-fitted imputation.
Only four centers and one split/estimator seed are used. Fold SD and paired differences are descriptive, not independent confidence intervals or superiority tests. Existing formulas, configuration and research history informed this exploratory study.
There is no calibration or threshold tuning. Both designs must gain at least 0.005 balanced accuracy, lose no more than 0.01 AUC and increase log loss no more than 0.02 for the predeclared gate. A passed historical gate alone still cannot justify clinical validation or automatic release promotion.
