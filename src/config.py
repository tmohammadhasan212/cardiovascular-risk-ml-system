"""Configuration for the heart-disease classification research system."""

from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict
from src.problem_definition import PROJECT_TITLE


class Settings(BaseSettings):
    # Base paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DATA_PATH: Path = DATA_DIR / "raw" / "heart_disease.csv"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    MODELS_DIR: Path = BASE_DIR / "models"
    ACTIVE_MODEL_DIR: Path = MODELS_DIR / "deployed" / "multicenter-app-1"
    MODEL_PATH: Path = ACTIVE_MODEL_DIR / "model.joblib"
    METADATA_PATH: Path = ACTIVE_MODEL_DIR / "metadata.json"

    # Application settings
    APP_NAME: str = PROJECT_TITLE
    APP_VERSION: str = "2.1.0"
    APP_ENV: str = "development"
    DEBUG: bool = True
    PORT: int = 8000

    # Persistence settings
    DATABASE_URL: str = "sqlite:///./cardio_risk.db"

    # Reproducibility & ML parameters
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.20
    CV_FOLDS: int = 5

    # Features schema definition
    TARGET_COLUMN: str = "target"

    NUMERICAL_FEATURES: List[str] = [
        "age",
        "trestbps",
        "chol",
        "thalach",
        "oldpeak",
        "ca",
    ]

    CATEGORICAL_FEATURES: List[str] = [
        "sex",
        "cp",
        "fbs",
        "restecg",
        "exang",
        "slope",
        "thal",
    ]

    ALL_FEATURE_COLUMNS: List[str] = [
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
    ]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
