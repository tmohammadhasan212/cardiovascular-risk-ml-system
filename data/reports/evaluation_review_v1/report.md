# Weakness 2: evaluation audit and stability

The frozen seven-family/four-config search is assessed repeatedly, not expanded to chase better scores. All 27 outer evaluations use only the 734 historical source-training records; the 184 reused holdout and external cohort are not scored.

## Repeated nested results

| Scheme | Stage | Mean outer AUC | Range of repeat mean AUC | Mean outer balanced accuracy |
| --- | --- | ---: | --- | ---: |
| held_out_site | selected | 0.7888 | 0.7852–0.7920 | 0.7233 |
| held_out_site | dummy | 0.5000 | 0.5000–0.5000 | 0.5000 |
| stratified_split | selected | 0.8722 | 0.8690–0.8767 | 0.8004 |
| stratified_split | dummy | 0.5000 | 0.5000–0.5000 | 0.5000 |

Stratified scheme: split seeds 17/42/73, estimator seed fixed at 42, outer5/inner3. Site scheme: fixed four held-out centers/three inner centers, estimator seeds 17/42/73. Those two schemes assess different generalization settings and sources of variability.

## Selection frequency

| Scheme | Family | Outer selections |
| --- | --- | ---: |
| held_out_site | Logistic Regression | 3 |
| held_out_site | Random Forest | 9 |
| stratified_split | Logistic Regression | 8 |
| stratified_split | Random Forest | 1 |
| stratified_split | Support Vector Machine | 6 |

## Per-record decision variation

- held_out_site: 54/734 source rows receive different selected class decisions across the three repeats.
- stratified_split: 76/734 source rows receive different selected class decisions across the three repeats.

## Completion and remaining limit

Technical evaluation-workflow improvements are delivered: strict fold checks, whole-search nested evaluation, separate split/estimator sensitivity, a fitted dummy baseline, frozen selections/bundles, exact memberships, native predictions, reproducibility evidence and corrected current documentation.
Fresh representative validation remains unavailable for the active 13-feature contract. Repeated splitting cannot make previously inspected data independent. Thus the procedural part of weakness 2 is addressed; prospective/external confirmation remains pending suitable data.
No best repeat, best outer fold or post-hoc winning model is promoted. Native SVC decisions can differ from probability >=0.5. Dummy prior scores may have zero sensitivity or specificity; its within-outer-fold AUC is 0.5 when both classes are present, while pooled OOF AUC need not be.
Outer folds and repeats share observations and training data. Their SD/range describes sensitivity, not an independent-sample confidence interval or a significance test. Only three seeds and four historical sites are available. Pooled OOF score metrics mix scores from separately fitted models and remain secondary.
Historical memberships show no observed record/exact-feature leakage, but patient identifiers are unavailable. The original full-cohort held-out-site experiments used a different training population from this source-only review; their reported scores must not be presented as interchangeable.
See historical_audit.json, repeat/outer/stability/error CSVs, saved fold decisions and validation.json. The active release, source data and historical reports are preserved.
