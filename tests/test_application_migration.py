"""Versioned UCI inputs, active artifacts, training-only SHAP and mixed history."""

import csv
import io
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from app.database.repository import PredictionRepository
from src.config import settings
from src.models.predict import PredictionEngine, get_prediction_engine
from tests.conftest import TestingSessionLocal


@pytest.fixture
def payload():
    return {"input_schema_version": "uci-heart-v1", "age": 60, "sex": 1, "cp": 4,
            "trestbps": 140, "chol": 240, "fbs": 0, "restecg": 1, "thalach": 145,
            "exang": 1, "oldpeak": -1.0, "slope": 3, "ca": 1, "thal": 7}


@pytest.mark.parametrize("field,value", [("cp", 0), ("slope", 0), ("thal", 1),
                                            ("thal", 2), ("thal", 4), ("thal", 5),
                                            ("input_schema_version", "legacy-ui-v1"),
                                            ("chol", 0), ("oldpeak", "Infinity")])
def test_legacy_and_invalid_inputs_are_rejected(client, payload, field, value):
    payload[field] = value
    assert client.post("/api/v1/predict", json=payload).status_code == 422
    assert client.get("/api/v1/history").status_code == 403
    with TestingSessionLocal() as db:
        assert PredictionRepository.get_total_count(db) == 0


def test_explicit_schema_version_is_required_even_for_overlapping_codes(client, payload):
    del payload["input_schema_version"]
    assert client.post("/api/v1/predict", json=payload).status_code == 422


def test_active_prediction_and_probability_space_shap_match_saved_model(operator_client, payload):
    client = operator_client
    response = client.post("/api/v1/predict?persist=true", json=payload)
    assert response.status_code == 200
    result = response.json()
    engine = get_prediction_engine()
    X = pd.DataFrame([payload])[settings.ALL_FEATURE_COLUMNS]
    score = engine.pipeline.predict_proba(X)[0, 1]
    assert result["model_name"] == "AdaBoost"
    assert result["model_version"] == "multicenter-app-1"
    assert result["input_schema_version"] == "uci-heart-v1"
    assert result["prediction"] == int(engine.pipeline.predict(X)[0])
    assert result["probability"] == round(float(score), 4)
    assert result["explanation_status"] == "available"
    assert result["explanation_units"] == "probability"
    assert {row["base_feature"] for row in result["feature_attributions"]} == set(settings.ALL_FEATURE_COLUMNS)
    reconstructed = result["explanation_base_value"] + sum(row["attribution"] for row in result["feature_attributions"])
    assert reconstructed == pytest.approx(score, abs=1e-6)
    history = client.get(f"/api/v1/history/{result['id']}").json()
    assert history["patient_data"]["cp"] == 4
    assert history["patient_data"]["thal"] == 7
    assert history["patient_data"]["oldpeak"] == -1


def test_background_and_global_summary_exclude_every_test_record():
    engine = get_prediction_engine()
    report = json.loads((settings.BASE_DIR / "data/reports/model_selection/combined.json").read_text())
    assert len(engine.background_raw) == 734
    assert engine.background_raw.index.tolist() == report["train_ids"]
    assert not set(engine.background_raw.index) & set(report["test_ids"])
    assert set(engine.metadata["global_explanation_ids"]) <= set(report["train_ids"])
    assert len(engine.metadata["global_explanation_ids"]) == 32
    assert engine.explainer.explainer.data.data.shape[0] == 30


def test_corrupt_release_fails_closed(tmp_path):
    source = settings.METADATA_PATH.parent
    for name in ["model.joblib", "background.csv", "metadata.json"]:
        shutil.copyfile(source / name, tmp_path / name)
    (tmp_path / "background.csv").write_text("corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        PredictionEngine(tmp_path / "model.joblib", tmp_path / "metadata.json")


def test_analytics_uses_active_model_and_separate_site_experiments(client):
    info = client.get("/api/v1/analytics/model-info").json()
    assert info["model_name"] == "AdaBoost"
    assert info["training_samples"] == 734 and info["test_samples"] == 184
    assert info["eligible_samples"] == 918 and info["sites"] == 4
    assert info["probability_calibrated"] is False
    assert info["test_metrics"]["confusion_matrix"] == {"tn": 64, "fp": 18, "fn": 13, "tp": 89}
    validation = client.get("/api/v1/analytics/validation-summary").json()
    assert len(validation["held_out_sites"]) == 4
    assert {r["selected_model"] for r in validation["held_out_sites"]} == {"Random Forest", "Logistic Regression"}
    assert "not the active combined model" in validation["scope"]
    curves = client.get("/api/v1/analytics/curves").json()
    assert len(curves["roc_curve"]["fpr"]) > 2
    importance = client.get("/api/v1/analytics/global-importance").json()
    assert {r["feature"] for r in importance} == set(settings.ALL_FEATURE_COLUMNS)


def test_explanation_failure_is_explicit_without_fake_attributions(client, payload, monkeypatch):
    monkeypatch.setattr(get_prediction_engine().explainer, "explain_patient", lambda *a, **k: [])
    result = client.post("/api/v1/predict", json=payload).json()
    assert result["explanation_status"] == "unavailable"
    assert result["feature_attributions"] == []
    assert result["explanation_base_value"] is None
    assert result["id"] is None


def test_legacy_history_is_preserved_and_exports_encoding_version(operator_client, payload):
    client = operator_client
    old = {k: v for k, v in payload.items() if k != "input_schema_version"}
    old.update(cp=0, slope=0, thal=1)
    with TestingSessionLocal() as db:
        legacy = PredictionRepository.create_prediction(db, old, {
            "prediction": 0, "probability": .2, "risk_tier": "Low Risk", "model_version": "1.0.0"})
        legacy_id = legacy.id
    assert client.post("/api/v1/predict?persist=true", json=payload).status_code == 200
    legacy = client.get(f"/api/v1/history/{legacy_id}").json()
    assert legacy["patient_data"]["cp"] == 0 and legacy["patient_data"]["thal"] == 1
    assert legacy["input_schema_version"] == "legacy-unverified"
    rows = list(csv.DictReader(io.StringIO(client.get("/api/v1/history/export/csv").text)))
    assert {r["input_schema_version"] for r in rows} == {"uci-heart-v1", "legacy-unverified"}


def test_legacy_training_cannot_overwrite_active_release(tmp_path, monkeypatch):
    from src.models import train
    model_path, metadata_path = tmp_path / "active.joblib", tmp_path / "active.json"
    model_path.write_bytes(b"protected model")
    metadata_path.write_text("protected metadata")
    monkeypatch.setattr(settings, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(settings, "MODEL_PATH", model_path)
    monkeypatch.setattr(settings, "METADATA_PATH", metadata_path)
    monkeypatch.setattr(train, "train_and_compare_models", lambda *args: ({"test": "pipeline"}, {"test": "metadata"}))
    train.run_training_pipeline()
    assert model_path.read_bytes() == b"protected model"
    assert metadata_path.read_text() == "protected metadata"
    assert (tmp_path / "cleveland-retrained/best_model.joblib").exists()
    assert json.loads((tmp_path / "cleveland-retrained/model_metadata.json").read_text()) == {"test": "metadata"}
