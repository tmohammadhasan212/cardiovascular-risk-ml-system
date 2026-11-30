# Explainable Heart Disease Classification — current thesis outline

The current scientific narrative and numerical findings are in
[the research report](../docs/research_report.md). This outline supersedes the
[original Cleveland-era draft](archive/thesis_structure_and_draft_original.md).
The original Word document and its generator are historical; see [artifact status](README.md).

1. **Introduction:** recorded disease-presence classification in historical UCI
   cohorts; research questions, retrospective scope and lack of future horizon.
2. **Data and target:** four cohorts, 920 raw/918 eligible records, UCI `num > 0`,
   13 coded predictors, missingness, duplicate policy and 734/184 partition roles.
3. **Methods:** fold-fitted preprocessing, seven frozen family grids, nested
   selection, source-center exclusion, dummy baseline and native class decisions.
4. **Evaluation integrity:** 27 outer evaluations, split versus estimator
   sensitivity, population overlap, historical holdout reuse and exact-match checks.
5. **Controlled comparison and statistics:** paired outer records, fixed-grid
   limits, conditional intervals, overlap correction, four-center limitations,
   multiple comparisons and exploratory research history.
6. **Results:** selected-procedure AUC 0.8722/0.7888 for mixture/excluded-center
   designs, historical active AdaBoost AUC 0.9099 and accuracy 0.8315, unsuccessful
   predefined improvement gates; distinguish populations and estimands.
7. **Explainability and implementation:** model-score SHAP associations, explicit
   class/uncalibrated-score separation, versioned API, history and compatibility.
8. **Discussion:** task limitations, missingness, limited transfer evidence,
   calibration and causal limitations, fresh compatible 13-input validation need.
9. **Conclusion:** reproducible retrospective research contribution; no validated
   future cardiovascular-risk, screening, diagnosis or treatment claim.

Every result table should cite its frozen report/plan. Do not treat repeated
predictions as new people, fold SD as independent confidence bounds, or the
three-feature external experiment as validation of the live 13-input model.
