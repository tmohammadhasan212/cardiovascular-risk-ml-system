# Defense preparation notes

These answers are drafted from repository evidence, with AI assistance. They are
preparation material; the author must rewrite them in their own words, check
understanding and rehearse aloud. The requested oral-defense completion criterion
cannot be verified by editing a document. See [authorship status](authorship.md).

## Why nested validation?

The inner folds choose a configuration using only the outer training population. The outer fold then evaluates that complete selection procedure on records excluded from those choices. Tuning and reporting on the same fold would make the estimate optimistic. Our historical exploratory workflow still has adaptive research-history limits; nesting does not erase those.

## Why exclude one source center?

A random mixture split can place records from each center on both sides, hiding source differences. Excluding a center asks how a procedure transfers to an observed source it did not train on in that fold. Only four historical centers are available, so this is not representative evidence for all future centers. The research folds also differ from the live AdaBoost holdout benchmark.

## What does the dummy baseline show?

The dummy learns only the training label prior and ignores the measurements. Its within-fold ROC-AUC is 0.5, giving a reference for discrimination without useful predictors. Accuracy can still vary greatly with prevalence and the native class decision. Pooled scores across folds can differ from the mean within-fold AUC because training priors differ.

## Why call intervals conditional?

The statistical review resamples cases while holding the existing fitted predictions fixed. Shared weights retain pairing across families and repeated predictions of the same case. The intervals condition on the observed center/target counts, models and research choices. They omit full refitting and uncertainty from new centers, so they are not clinical reliability bounds.

## What does Holm correction do?

Many comparisons give more opportunities for chance findings. Holm orders the p-values and adjusts them within one declared family of 84 tests. It can control familywise error when the input p-values and their assumptions are valid. It cannot repair source dependence, research-history bias or invalid test assumptions.

## Why stop tuning?

Several bounded candidate studies failed their adoption gates, including the native-missingness follow-up. Continuing to reopen the same historical data for tiny gains would weaken the evidence for those gains. The recorded decision was to prioritize compatible fresh data while retaining the active model. This does not prove that no better model exists or that an accuracy ceiling has been reached.

## What can SHAP explain?

SHAP allocates a model-output difference across inputs relative to a chosen reference distribution. It can show which recorded measurements contribute to this fitted output and whether explanations reconstruct that output. It does not show disease causes, treatment effects or how changing a measurement would change a real outcome. Stability checks and training-only backgrounds constrain computation, not clinical validity.

## Why did the active model remain uncalibrated?

Fixed Sigmoid improved observed Brier score and log loss in the calibration study. The complete inner-selected procedure still worsened excluded-center log loss enough to fail its safeguard. Promoting it based only on the favorable fixed result would ignore the declared selection criterion. The interface therefore labels the served score as uncalibrated rather than an individual disease probability.

## What is the main data limitation?

There are 918 eligible records from four historical diagnostic cohorts, with missingness and source differences. Repeated folds are more evaluations of those records, not additional people. Patient identifiers are unavailable and the historical holdout has already been reused. The separate external dataset has a different predictor schema and does not validate our full-input application.

## What would new data change?

A useful cohort would need compatible definitions for all thirteen measurements and the recorded-presence target. Before looking at its outcomes, freeze the model, preprocessing, intended use and evaluation plan. Assess discrimination, calibration, errors and group denominators with suitable uncertainty and provenance checks. A future-event prediction task would require a separately defined outcome horizon and new validation design.

Sources: [methodology](methodology.md), [statistical review](statistical_review.md),
[calibration](calibration_review.md), [explanation audit](explanation_review.md),
[stopping review](native_missingness_and_stopping.md), [data dictionary](../data/README.md).
