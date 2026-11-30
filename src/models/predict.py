"""Disease-label classification and model-score explanations for research."""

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
from src.problem_definition import LEGACY_TIERS, VERIFIED_MODEL_VERSIONS, prediction_semantics, score_band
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
        if self.metadata.get("model_version") not in VERIFIED_MODEL_VERSIONS:
            raise ValueError("Model version has no registered disease-presence semantics")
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
        """Classify the recorded disease label and explain the uncalibrated output."""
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

        # Preserve legacy wire values; these are display bands, not clinical tiers.
        risk_tier = LEGACY_TIERS[score_band(prob)]

        # Validate the complete grouped explanation before exposing any part.
        attributions, explanation_base = [], None
        if self.explainer:
            try:
                with self._explanation_lock:
                    encoded = self.explainer.explain_patient(patient_dict, top_n=100)
                    grouped = {}
                    for row in encoded:
                        name = row["base_feature"]
                        if name not in settings.ALL_FEATURE_COLUMNS:
                            raise ValueError("Unexpected explanation feature")
                        grouped[name] = grouped.get(name, 0.0) + row["attribution"]
                    if set(grouped) != set(settings.ALL_FEATURE_COLUMNS):
                        raise ValueError("Incomplete explanation coverage")
                    values = np.asarray(list(grouped.values()), dtype=float)
                    base = self.explainer.base_value()
                    if not np.isfinite(values).all() or abs(base + values.sum() - prob) > 1e-6:
                        raise ValueError("Grouped explanation reconstruction failed")
                    attributions = [{"feature": name, "base_feature": name,
                                     "patient_value": patient_dict[name], "attribution": value,
                                     "abs_attribution": abs(value),
                                     "score_direction": "increases_score" if value > 0 else "decreases_score" if value < 0 else "neutral",
                                     "direction": "increases_risk" if value > 0 else "decreases_risk" if value < 0 else "neutral"}
                                    for name, value in grouped.items()]
                    attributions.sort(key=lambda row: row["abs_attribution"], reverse=True)
                    explanation_base = base
            except Exception:
                # Classification remains available; invalid explanations do not.
                attributions, explanation_base = [], None

        return {
            **prediction_semantics(pred, round(prob, 4), risk_tier),
            "prediction": pred,
            "probability": round(prob, 4),
            "risk_tier": risk_tier,
            "model_version": self.metadata.get("model_version", settings.APP_VERSION),
            "model_name": self.metadata.get("model_name", "Heart Disease Classifier"),
            "feature_attributions": attributions,
            "input_schema_version": self.metadata["input_schema_version"],
            "explanation_status": "available" if attributions else "unavailable",
            "explanation_method": "Kernel SHAP" if attributions else None,
            "explanation_units": "probability" if attributions else None,
            "explanation_score_units": "model_output_0_to_1" if attributions else None,
            "explanation_base_value": explanation_base,
            "disclaimer": (
                "Research classification of historical disease-presence labels. "
                "The model score is uncalibrated and is not future-event risk or a clinical diagnosis."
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
