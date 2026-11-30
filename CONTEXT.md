# Heart Disease Classification Research

This project studies classification of recorded disease-presence labels in
historical UCI heart-disease cohorts and explains the fitted models' outputs.

## Language

**Disease-presence classification**:
Classification of the disease label recorded with an assessment's measurements.
_Avoid_: future cardiovascular risk prediction, five-year risk, ten-year risk

**Predicted class**:
A fitted model's estimate of the recorded disease-presence label; it is not a
clinical diagnosis or patient clearance.
_Avoid_: diagnosis result, healthy patient, confirmed disease

**Model score**:
The uncalibrated positive-label output of a fitted classifier, expressed on its
bounded output scale.
_Avoid_: individual disease probability, future-event probability, clinical risk

**Score band**:
A display grouping of model scores with no established clinical action threshold.
_Avoid_: low-risk patient, high-risk patient, validated risk category

**Feature contribution**:
A feature's contribution to the fitted model's output relative to its explanation
reference; it is an association within that model.
_Avoid_: protective effect, disease cause, causal risk contribution

**Historical source benchmark**:
Previously inspected UCI records used for model development and retrospective
evaluation.
_Avoid_: prospective validation, fresh independent test
