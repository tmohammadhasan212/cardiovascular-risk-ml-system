"""FastAPI router for model metadata, 7-algorithm comparison, and research analytics."""

from fastapi import APIRouter, status

from src.models.predict import get_prediction_engine
from src.problem_definition import problem_definition

router = APIRouter(prefix="/api/v1/analytics", tags=["Analytics & Research"])


def load_metadata_cached():
    """Load model evaluation metadata JSON from disk."""
    return get_prediction_engine().metadata


@router.get("/problem-definition", summary="Research target, score meaning and intended use")
def get_problem_definition():
    return problem_definition()


@router.get(
    "/model-info",
    status_code=status.HTTP_200_OK,
    summary="Get active model metadata and test set metrics",
)
def get_model_info():
    meta = load_metadata_cached()
    return {
        "problem_definition": problem_definition(),
        "model_name": meta.get("model_name"),
        "model_version": meta.get("model_version"),
        "trained_at": meta.get("trained_at"),
        "training_samples": meta.get("training_samples"),
        "test_samples": meta.get("test_samples"),
        "best_hyperparameters": meta.get("best_hyperparameters"),
        "best_cv_roc_auc": meta.get("best_cv_roc_auc"),
        "test_metrics": meta.get("test_metrics"),
        "features": meta.get("features"),
        "input_schema_version": meta["input_schema_version"],
        "eligible_samples": meta["eligible_samples"],
        "raw_samples": meta["raw_samples"],
        "sites": meta["sites"],
        "nested_selection_summary": meta["nested_selection_summary"],
        "probability_calibrated": meta["probability_calibrated"],
        "score_band_note": meta["score_band_note"],
        "limitations": meta["limitations"],
        "explanation_method": meta["explanation_method"],
        "explanation_units": meta["explanation_units"],
        "global_explanation_sample_size": meta["global_explanation_sample_size"],
    }


@router.get(
    "/model-comparison",
    status_code=status.HTTP_200_OK,
    summary="Get cross-validation comparison across all 7 evaluated algorithms",
)
def get_model_comparison():
    meta = load_metadata_cached()
    return meta.get("model_comparison", {})


@router.get(
    "/global-importance",
    status_code=status.HTTP_200_OK,
    summary="Get global feature importance values from SHAP",
)
def get_global_importance():
    meta = load_metadata_cached()
    return meta.get("global_importance", [])


@router.get(
    "/curves",
    status_code=status.HTTP_200_OK,
    summary="Get ROC curve and Precision-Recall curve coordinates",
)
def get_evaluation_curves():
    meta = load_metadata_cached()
    return {
        "roc_curve": meta.get("roc_curve", {}),
        "pr_curve": meta.get("pr_curve", {}),
    }


@router.get("/validation-summary", summary="Historical held-out-source-center selection experiments")
def get_validation_summary():
    meta = load_metadata_cached()
    return {"held_out_sites": meta["held_out_sites"],
            "nested_selection_summary": meta["nested_selection_summary"],
            "scope": "Each site row evaluates its own training-selected model; not the active combined model.",
            "limitations": meta["limitations"]}
