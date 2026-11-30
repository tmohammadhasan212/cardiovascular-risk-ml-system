"""Prediction service coordinating inference, explainability, and database persistence."""

from typing import Any, Dict, List
from sqlalchemy.orm import Session

from app.database.models import PredictionRecord
from app.database.repository import PredictionRepository
from app.schemas.prediction import PatientInputSchema
from src.models.predict import get_prediction_engine


class PredictionService:
    """Orchestrates disease-label classification, score explanations and persistence."""

    @property
    def engine(self):
        from fastapi import HTTPException
        from app.observability import record_error
        try:
            return get_prediction_engine()
        except Exception as exc:
            record_error("model_unavailable", exc)
            raise HTTPException(503, "Prediction service is unavailable. Please retry later.", headers={"Retry-After": "5"}) from None

    def process_patient_prediction(
        self,
        db: Session,
        patient_input: PatientInputSchema,
        persist: bool = False,
        commit: bool = True,
    ) -> Dict[str, Any]:
        """Run patient prediction, compute SHAP attributions, and persist record."""
        patient_dict = patient_input.to_features_dict()

        # Run inference and SHAP local attribution
        prediction_result = self.engine.predict_patient(patient_dict)

        record_id = None
        created_at_str = None

        if persist:
            record: PredictionRecord = PredictionRepository.create_prediction(
                db=db,
                patient_data=patient_dict,
                prediction_result=prediction_result,
                commit=commit,
            )
            record_id = record.id
            created_at_str = record.created_at.isoformat() if record.created_at else None

        prediction_result["id"] = record_id
        prediction_result["created_at"] = created_at_str

        return prediction_result

    def process_batch_predictions(
        self,
        db: Session,
        patients: List[PatientInputSchema],
        persist: bool = False,
        commit: bool = True,
    ) -> List[Dict[str, Any]]:
        """Run batch inference for multiple patient records."""
        results = [self.process_patient_prediction(db, patient, persist=False) for patient in patients]
        if persist:
            try:
                records = [PredictionRepository.create_prediction(
                    db, patient.to_features_dict(), result, commit=False
                ) for patient, result in zip(patients, results)]
                if commit:
                    db.commit()
                else:
                    db.flush()
                for record, result in zip(records, results):
                    result["id"] = record.id
                    result["created_at"] = record.created_at.isoformat() if record.created_at else None
            except Exception:
                db.rollback()
                raise
        return results



prediction_service = PredictionService()


def get_prediction_service() -> PredictionService:
    """Retrieve singleton instance of PredictionService."""
    return prediction_service
