"""Canonical disease-presence semantics, separate from legacy wire/storage names."""

import math

PROJECT_TITLE = "Explainable Heart Disease Classification"
TASK_ID = "uci-heart-presence-v1"
SCORE_LABELS = {"low": "Low model score", "middle": "Middle model score", "high": "High model score"}
LEGACY_TIERS = {"low": "Low Risk", "middle": "Moderate Risk", "high": "High Risk"}
LEGACY_TO_BAND = {value: key for key, value in LEGACY_TIERS.items()}
CLASS_LABELS = {0: "Disease absent (model class)", 1: "Disease present (model class)"}
VERIFIED_MODEL_VERSIONS = frozenset({"multicenter-app-1"})


def score_band(score):
    """Display-only bands on the unrounded output; no clinical threshold claim."""
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Model score must be finite and in [0,1]")
    return "low" if score < .35 else "middle" if score < .65 else "high"


def prediction_semantics(prediction, score, legacy_tier, *, verified=True):
    """Read stored bands as recorded, avoiding reclassification after rounding."""
    if verified and (prediction not in CLASS_LABELS or legacy_tier not in LEGACY_TO_BAND):
        raise ValueError("Verified classification must use the declared class/band contract")
    band = LEGACY_TO_BAND.get(legacy_tier)
    return {"task_id": TASK_ID if verified else None,
            "prediction_label": CLASS_LABELS[prediction] if verified else "Unverified legacy class",
            "model_score": score, "score_band": band,
            "score_band_label": SCORE_LABELS.get(band, "Unverified score band"),
            "score_calibrated": False if verified else None,
            "target_timeframe": "recorded_assessment" if verified else None,
            "prediction_horizon": None}


def problem_definition():
    return {"task_id": TASK_ID, "title": PROJECT_TITLE, "task_type": "binary_disease_presence_classification",
            "short_description": "Classify recorded disease-presence labels in historical UCI data.",
            "research_question": "How do seven machine-learning families classify historical UCI disease-presence labels under nested source-mixture and excluded-center evaluation, with uncertainty and model explanations?",
            "target_source": "UCI Heart Disease num label", "target_mapping": {"0": 0, "1": 1, "2": 1, "3": 1, "4": 1},
            "class_labels": {str(k): v for k, v in CLASS_LABELS.items()}, "target_timeframe": "recorded_assessment",
            "prediction_horizon": None, "score_calibrated": False,
            "score_semantics": "Uncalibrated positive-label model output; not an individual disease probability or future-event probability.",
            "score_band_cutoffs": [.35, .65], "score_band_labels": dict(SCORE_LABELS),
            "score_band_semantics": "Display conventions computed before rounding; not validated clinical categories or action thresholds.",
            "input_context": "All 13 recorded measurements include diagnostic test findings; this is not a pre-test screening model.",
            "intended_use": "Retrospective research and educational demonstration", "clinical_validity_established": False,
            "source": "https://archive.ics.uci.edu/dataset/45/heart+disease"}
