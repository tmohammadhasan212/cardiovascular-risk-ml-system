"""Package the selected multi-center model and training-only explanation data."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.download import ROOT
from src.data.multicenter import FEATURES
from src.models.interpret import ModelExplainer

RELEASE_DIR = ROOT / "models/deployed/multicenter-app-1"
INPUT_SCHEMA = "uci-heart-v1"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_release(destination=RELEASE_DIR):
    destination = Path(destination)
    source = ROOT / "models/multicenter/combined"
    reports = ROOT / "data/reports/model_selection"
    report = json.loads((reports / "combined.json").read_text())
    manifest = json.loads((reports / "run_manifest.json").read_text())
    cohort_path = ROOT / "data/processed/heart_disease_multicenter.csv"
    if sha256(cohort_path) != manifest["cohort_sha256"]:
        raise ValueError("Cohort differs from the model-selection run")
    cohort = pd.read_csv(cohort_path).set_index("record_id")
    train_ids, test_ids = report["train_ids"], report["test_ids"]
    if set(train_ids) & set(test_ids):
        raise ValueError("Overlapping release training/test IDs")
    pipeline = joblib.load(source / "best_model.joblib")
    selected = report["selection"]["selected_model"]
    evaluation = report["models"][selected]["test"]
    np.testing.assert_allclose(pipeline.predict_proba(cohort.loc[test_ids, FEATURES])[:, 1],
                               [p["probability"] for p in evaluation["predictions"]], rtol=0, atol=1e-12)
    background = cohort.loc[train_ids, FEATURES]
    # Global summaries explain a deterministic training sample; background uses training only.
    sample = background.sample(n=min(32, len(background)), random_state=42)
    explainer = ModelExplainer(pipeline, background, probability_space=True)
    explainer.background_transformed = pipeline.named_steps["preprocessor"].transform(sample)
    importance = explainer.get_global_importance(top_n=50)
    if not importance:
        raise ValueError("Could not compute release SHAP importance")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "model.joblib").write_bytes((source / "best_model.joblib").read_bytes())
    background.to_csv(destination / "background.csv", index_label="record_id")
    summary = []
    for site in ["cleveland", "hungarian", "switzerland", "va"]:
        site_run = json.loads((reports / f"leave_out_{site}.json").read_text())
        name = site_run["selection"]["selected_model"]
        summary.append({"site": site, "selected_model": name,
                        "training_samples": site_run["train_records"], "test_samples": site_run["test_records"],
                        "test_metrics": site_run["models"][name]["test"]["metrics"]})
    metadata = {
        "model_name": selected, "model_version": destination.name,
        "input_schema_version": INPUT_SCHEMA, "features": FEATURES,
        "training_samples": len(train_ids), "test_samples": len(test_ids),
        "eligible_samples": len(cohort), "raw_samples": 920, "sites": 4,
        "best_hyperparameters": report["selection"]["model_comparison"][selected]["best_params"],
        "best_cv_roc_auc": report["selection"]["model_comparison"][selected]["cv_roc_auc_mean"],
        "model_comparison": report["selection"]["model_comparison"],
        "test_metrics": evaluation["metrics"], "roc_curve": evaluation["roc_curve"],
        "pr_curve": evaluation["pr_curve"], "global_importance": importance,
        "explanation_method": "Kernel SHAP", "explanation_units": "probability",
        "explanation_background_ids": train_ids, "global_explanation_ids": sample.index.tolist(),
        "explanation_background_size": 30, "explanation_nsamples": 256,
        "global_explanation_sample_size": len(sample),
        "nested_selection_summary": report["nested_selection_cv"]["summary"],
        "held_out_sites": summary, "probability_calibrated": False,
        "score_band_note": "Display bands at 0.35 and 0.65 are prototype conventions, not validated clinical thresholds.",
        "limitations": ["Historical diagnostic cohorts; scores describe disease presence, not future cardiovascular events.",
                        "Probabilities are uncalibrated model scores.",
                        "Small samples, substantial missingness, and site differences limit generalization.",
                        "Holdouts were reused in earlier research experiments.",
                        "Per-site rows describe independently selected site models, not the active combined model."],
        "source_manifest": manifest,
        "files": {name: sha256(destination / name) for name in ["model.joblib", "background.csv"]},
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(f"Packaged {selected} with {len(background)} training-only background rows at {destination}")
    return metadata


if __name__ == "__main__":
    build_release()
