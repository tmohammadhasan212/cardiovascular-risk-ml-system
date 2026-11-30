"""FastAPI router for disease-label classification and batch demonstration."""

from typing import List
from fastapi import APIRouter, Depends, HTTPException, Body, status
from src.config import settings
from app.observability import record_error, safe_rollback
from app.security import authorize_persistence
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.schemas.prediction import (
    PatientInputSchema,
    PredictionResponseSchema,
)
from app.services.prediction_service import get_prediction_service, PredictionService

router = APIRouter(prefix="/api/v1/predict", tags=["Prediction"], dependencies=[Depends(authorize_persistence)])


@router.post(
    "",
    response_model=PredictionResponseSchema,
    status_code=status.HTTP_200_OK,
    summary="Estimate disease presence using versioned UCI inputs",
    description=(
        "Requires input_schema_version=uci-heart-v1 and 13 measured UCI-coded features. "
        "Returns a predicted dataset class, uncalibrated model_score, display-only score_band "
        "and local SHAP contributions. There is no future-event horizon. Storage defaults off. persist=true requires enabled history and operator authorization."
    ),
)
def predict_patient(
    patient_input: PatientInputSchema,
    persist: bool = False,
    db: Session = Depends(get_db),
    service: PredictionService = Depends(get_prediction_service),
):
    try:
        result = service.process_patient_prediction(
            db=db, patient_input=patient_input, persist=persist
        )
        return result
    except Exception as exc:
        record_error("prediction_failed", exc)
        safe_rollback(db)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction could not be completed. Please retry.",
        )


@router.post(
    "/batch",
    response_model=List[PredictionResponseSchema],
    status_code=status.HTTP_200_OK,
    summary="Batch disease-presence classification",
    description="Evaluate an array of versioned UCI inputs sequentially; Storage defaults off; persist=true requires operator authorization. Batch size is limited.",
)
def predict_batch(
    patients: List[PatientInputSchema] = Body(..., min_length=1, max_length=settings.MAX_BATCH_SIZE),
    persist: bool = False,
    db: Session = Depends(get_db),
    service: PredictionService = Depends(get_prediction_service),
):
    try:
        results = service.process_batch_predictions(
            db=db, patients=patients, persist=persist
        )
        return results
    except Exception as exc:
        record_error("prediction_failed", exc)
        safe_rollback(db)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Batch prediction could not be completed. Please retry.",
        )
