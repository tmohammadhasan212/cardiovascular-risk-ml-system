"""Pydantic schemas for patient inputs, prediction responses, and history queries."""

from datetime import datetime
from typing import Any, Dict, List, Optional, Literal
from pydantic import BaseModel, ConfigDict, Field


class PatientInputSchema(BaseModel):
    """Clinical input parameters for patient cardiovascular assessment."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    input_schema_version: Literal["uci-heart-v1"] = Field(
        ..., description="Required encoding contract; legacy UI encodings are rejected"
    )

    age: int = Field(
        ...,
        ge=18,
        le=120,
        description="Patient age in completed years",
        examples=[58],
    )
    sex: int = Field(
        ...,
        ge=0,
        le=1,
        description="Biological sex: 1 = male, 0 = female",
        examples=[1],
    )
    cp: Literal[1, 2, 3, 4] = Field(
        ...,
        description="UCI chest pain: 1 typical, 2 atypical, 3 non-anginal, 4 asymptomatic",
        examples=[2],
    )
    trestbps: float = Field(
        ...,
        ge=60.0,
        le=260.0,
        description="Resting systolic blood pressure (mm Hg)",
        examples=[135.0],
    )
    chol: float = Field(
        ...,
        gt=0.0,
        description="Serum cholesterol (mg/dl)",
        examples=[245.0],
    )
    fbs: int = Field(
        ...,
        ge=0,
        le=1,
        description="Fasting blood sugar > 120 mg/dl: 1 = true, 0 = false",
        examples=[0],
    )
    restecg: int = Field(
        ...,
        ge=0,
        le=2,
        description="Resting ECG results: 0: normal, 1: ST-T wave abnormality, 2: left ventricular hypertrophy",
        examples=[1],
    )
    thalach: float = Field(
        ...,
        ge=50.0,
        le=250.0,
        description="Maximum heart rate achieved during exercise (bpm)",
        examples=[152.0],
    )
    exang: int = Field(
        ...,
        ge=0,
        le=1,
        description="Exercise-induced angina: 1 = yes, 0 = no",
        examples=[0],
    )
    oldpeak: float = Field(
        ...,
        ge=-10.0,
        le=10.0,
        description="ST depression induced by exercise relative to rest (mm)",
        examples=[1.2],
    )
    slope: Literal[1, 2, 3] = Field(
        ...,
        description="UCI ST slope: 1 upsloping, 2 flat, 3 downsloping",
        examples=[1],
    )
    ca: int = Field(
        ...,
        ge=0,
        le=3,
        description="Number of major vessels (0-3) colored by flourosopy",
        examples=[0],
    )
    thal: Literal[3, 6, 7] = Field(
        ...,
        description="UCI thallium stress test: 3 normal, 6 fixed defect, 7 reversible defect",
        examples=[3],
    )

    def to_features_dict(self) -> Dict[str, Any]:
        """Convert input schema to dictionary for model prediction."""
        return self.model_dump(exclude={"input_schema_version"})


class FeatureAttributionSchema(BaseModel):
    """Local explanation attribution for a specific feature from SHAP."""

    feature: str
    base_feature: str
    patient_value: Any
    attribution: float
    abs_attribution: float
    direction: str


class PredictionResponseSchema(BaseModel):
    """Standardized API response schema for patient prediction."""

    id: Optional[int] = None
    prediction: int = Field(
        ..., description="Predicted disease presence: 1 present, 0 absent"
    )
    probability: float = Field(
        ..., ge=0.0, le=1.0, description="Uncalibrated model probability score for disease presence"
    )
    risk_tier: str = Field(
        ..., description="Legacy-named display bands at 0.35/0.65; not validated clinical risk thresholds"
    )
    model_version: str
    model_name: str
    input_schema_version: str
    explanation_status: Literal["available", "unavailable"]
    explanation_method: Optional[str] = None
    explanation_units: Optional[str] = None
    explanation_base_value: Optional[float] = None
    feature_attributions: List[FeatureAttributionSchema] = Field(
        default_factory=list, description="All 13 feature contributions, grouped from encoded inputs, in probability units"
    )
    created_at: Optional[str] = None
    disclaimer: str = (
        "Academic machine-learning prototype for scientific evaluation. "
        "Not intended for clinical diagnosis or medical decision-making."
    )


class PredictionHistoryItemSchema(BaseModel):
    """Schema for individual persistent prediction record in history view."""

    id: int
    created_at: str
    patient_data: Dict[str, Any]
    prediction: int
    probability: float
    risk_tier: str
    model_version: str
    input_schema_version: str


class PredictionHistoryResponseSchema(BaseModel):
    """Paginated prediction history response."""

    total: int
    items: List[PredictionHistoryItemSchema]
    skip: int
    limit: int


class HealthResponseSchema(BaseModel):
    """Health check response schema."""

    status: str
    model_loaded: bool
    database_connected: bool
    version: str
