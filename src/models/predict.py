"""Inference and risk classification service with integrated explanation generation."""

import json
import hashlib
from threading import RLock
from pathlib import Path
from typing import Any, Dict, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import settings
from src.models.interpret import ModelExplainer
from src.data.multicenter import DOMAINS


class PredictionEngine:
    """Singleton-style inference engine managing the trained pipeline and SHAP explainer."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        metadata_path: Optional[Path] = None,
    ):
        self.model_path = model_path or settings.MODEL_PATH
        self.metadata_path = metadata_path or settings.METADATA_PATH
        self.pipeline: Optional[Pipeline] = None
        self.metadata: Optional[Dict[str, Any]] = None
        self.explainer: Optional[ModelExplainer] = None
        self._explanation_lock = RLock()

        self.load()

    def load(self):
        """Load pipeline artifact, metadata, and initialize explainer."""
        if not Path(self.model_path).exists():
            raise FileNotFoundError(
                f"Model artifact not found at {self.model_path}. Run 'python -m src.models.release' after multicenter training."
            )

        self.metadata = json.loads(Path(self.metadata_path).read_text())
        if self.metadata.get("input_schema_version") != "uci-heart-v1":
            raise ValueError("Active model requires the uci-heart-v1 release contract")
        if self.metadata.get("features") != settings.ALL_FEATURE_COLUMNS:
            raise ValueError("Active model feature contract mismatch")
        if set(self.metadata.get("files", {})) != {"model.joblib", "background.csv"}:
            raise ValueError("Active release must pin both model and background files")
        for name, expected in self.metadata["files"].items():
            path = self.model_path if name == "model.joblib" else Path(self.metadata_path).parent / name
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Active release checksum mismatch: {name}")
        self.pipeline = joblib.load(self.model_path)
        if not np.array_equal(self.pipeline.classes_, [0, 1]):
            raise ValueError("Active model class contract mismatch")
        self.background_raw = pd.read_csv(Path(self.metadata_path).parent / "background.csv", index_col="record_id")
        if self.background_raw.columns.tolist() != settings.ALL_FEATURE_COLUMNS:
            raise ValueError("Explanation background feature contract mismatch")
        if self.background_raw.index.tolist() != self.metadata["explanation_background_ids"]:
            raise ValueError("Explanation background membership mismatch")
        if len(self.background_raw) != self.metadata["training_samples"]:
            raise ValueError("Explanation background size mismatch")
        self.explainer = ModelExplainer(self.pipeline, self.background_raw, probability_space=True)

    def predict_patient(self, patient_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Perform cardiovascular risk prediction and generate SHAP attributions."""
        if self.pipeline is None:
            raise RuntimeError("Pipeline is not loaded.")

        # Ensure DataFrame formatted according to training schema
        df = pd.DataFrame([patient_dict])[settings.ALL_FEATURE_COLUMNS]
        if not np.isfinite(df.to_numpy(dtype=float)).all():
            raise ValueError("All feature measurements must be finite")
        for name, domain in DOMAINS.items():
            if patient_dict[name] not in domain:
                raise ValueError(f"Invalid UCI encoding for {name}")

        prob = float(self.pipeline.predict_proba(df)[0, 1])
        pred = int(self.pipeline.predict(df)[0])

        # Stratify risk tier based on clinical thresholds
        if prob < 0.35:
            risk_tier = "Low Risk"
        elif prob < 0.65:
            risk_tier = "Moderate Risk"
        else:
            risk_tier = "High Risk"

        # Generate local attributions
        if self.explainer:
            with self._explanation_lock:
                encoded = self.explainer.explain_patient(patient_dict, top_n=100)
            grouped = {}
            for row in encoded:
                name = row["base_feature"]
                grouped[name] = grouped.get(name, 0.0) + row["attribution"]
            attributions = [{"feature": name, "base_feature": name,
                             "patient_value": patient_dict[name], "attribution": value,
                             "abs_attribution": abs(value),
                             "direction": "increases_risk" if value > 0 else "decreases_risk" if value < 0 else "neutral"}
                            for name, value in grouped.items()]
            attributions.sort(key=lambda row: row["abs_attribution"], reverse=True)
        else:
            attributions = []

        return {
            "prediction": pred,
            "probability": round(prob, 4),
            "risk_tier": risk_tier,
            "model_version": self.metadata.get("model_version", settings.APP_VERSION),
            "model_name": self.metadata.get("model_name", "Cardiovascular ML Model"),
            "feature_attributions": attributions,
            "input_schema_version": self.metadata["input_schema_version"],
            "explanation_status": "available" if attributions else "unavailable",
            "explanation_method": "Kernel SHAP" if attributions else None,
            "explanation_units": "probability" if attributions else None,
            "explanation_base_value": float(self.explainer.explainer.expected_value) if attributions else None,
            "disclaimer": (
                "Academic machine-learning prototype for research demonstration. "
                "Not intended for medical diagnosis or clinical decision-making."
            ),
        }


# Global singleton instance for the application
prediction_engine: Optional[PredictionEngine] = None


def get_prediction_engine() -> PredictionEngine:
    """Retrieve or initialize the global PredictionEngine instance."""
    global prediction_engine
    if prediction_engine is None:
        prediction_engine = PredictionEngine()
    return prediction_engine
