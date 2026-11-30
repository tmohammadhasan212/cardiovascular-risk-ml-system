"""Configuration for the heart-disease classification research system."""

from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import SecretStr, Field, model_validator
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
    APP_VERSION: str = "2.2.0"
    APP_ENV: str = "development"
    DEBUG: bool = False
    PORT: int = 8000

    # Persistence settings
    DATABASE_URL: str = "sqlite:///./cardio_risk.db"

    # History is private, optional, and never enabled by a request alone.
    HISTORY_ENABLED: bool = False
    HISTORY_API_KEY: SecretStr | None = None
    CORS_ORIGINS: List[str] = Field(default_factory=list)
    MAX_CONCURRENT_PREDICTIONS: int = Field(2, ge=1, le=16)
    SQLITE_BUSY_TIMEOUT_SECONDS: float = Field(5, gt=0, le=30)
    MAX_BATCH_SIZE: int = Field(20, ge=1, le=100)

    @model_validator(mode="after")
    def validate_security_configuration(self):
        if self.HISTORY_ENABLED:
            key = self.HISTORY_API_KEY.get_secret_value() if self.HISTORY_API_KEY else ""
            if len(key) < 32 or not key.isascii() or any(c.isspace() for c in key):
                raise ValueError("Enabled history requires an ASCII access key of at least32 characters without whitespace")
        if "*" in self.CORS_ORIGINS:
            raise ValueError("CORS requires explicit origins; wildcard origins are not supported")
        return self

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
        hide_input_in_errors=True,
    )


settings = Settings()
