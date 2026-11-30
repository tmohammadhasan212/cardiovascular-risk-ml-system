"""Validate task semantics against synthetic baselines, without research scoring."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from src.config import settings
from src.models.predict import get_prediction_engine
from src.problem_definition import TASK_ID, problem_definition, score_band

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "data/reports/problem_definition_v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    baseline = json.loads((REPORT_DIR / "numerical_baseline.json").read_text())
    preserved = {}
    for name, expected in baseline["preserved_file_hashes"].items():
        actual = digest(ROOT / name)
        if actual != expected:
            raise ValueError(f"Preserved artifact changed: {name}")
        preserved[name] = actual

    engine = get_prediction_engine()
    examples = []
    for row in baseline["examples"]:
        frame = pd.DataFrame([row["inputs"]])[settings.ALL_FEATURE_COLUMNS]
        raw_score = float(engine.pipeline.predict_proba(frame)[0, 1])
        prediction = int(engine.pipeline.predict(frame)[0])
        result = engine.predict_patient(row["inputs"])
        if not np.isclose(raw_score, row["raw_score"], rtol=0, atol=1e-14):
            raise ValueError("Synthetic raw score changed")
        checks = {
            "native_class_unchanged": prediction == result["prediction"] == row["prediction"],
            "rounded_score_unchanged": result["model_score"] == result["probability"] == row["probability"],
            "legacy_tier_unchanged": result["risk_tier"] == row["risk_tier"],
            "band_matches_unrounded_score": result["score_band"] == score_band(raw_score),
            "explicit_task": result["task_id"] == TASK_ID,
            "no_future_horizon": result["prediction_horizon"] is None,
            "uncalibrated": result["score_calibrated"] is False,
        }
        if not all(checks.values()):
            raise ValueError(f"Synthetic regression failed: {checks}")
        examples.append({"prediction": prediction, "raw_score": raw_score,
                         "model_score": result["model_score"], "score_band": result["score_band"],
                         "checks": checks})

    # No lifespan context or history-writing calls: the user's database is untouched.
    with_no_startup = TestClient(app)
    contract = with_no_startup.get("/api/v1/analytics/problem-definition").json()
    if contract != problem_definition():
        raise ValueError("Public task definition disagrees with canonical contract")
    schema = app.openapi()
    properties = schema["components"]["schemas"]["PredictionResponseSchema"]["properties"]
    for key in ("probability", "risk_tier", "explanation_units"):
        if not properties[key].get("deprecated"):
            raise ValueError(f"Missing legacy deprecation: {key}")
    with_no_startup.close()

    source_files = [
        "src/problem_definition.py", "src/models/predict.py", "src/config.py",
        "app/main.py", "app/schemas/prediction.py", "app/database/models.py",
        "app/api/routes_history.py", "app/api/routes_analytics.py",
        "app/templates/index.html", "app/static/js/app.js", "app/static/css/styles.css",
        "docs/problem_definition.md", "docs/research_report.md",
    ]
    report = {
        "status": "passed", "task_id": TASK_ID,
        "scope": "Three synthetic examples and read-only contract checks only; no fitting, research cohort scoring or history writes",
        "preserved_file_hashes": preserved, "examples": examples,
        "application_version": schema["info"]["version"],
        "source_hashes": {name: digest(ROOT / name) for name in source_files},
        "history_compatibility_evidence": "tests/test_problem_definition.py: isolated history, canonical/legacy filters, stats aliases, CSV, unverified old rows and unchanged SQL columns",
    }
    for filename, value in (("validation.json", report), ("problem_definition.json", contract), ("openapi.json", schema)):
        (REPORT_DIR / filename).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    print("Task contract passed; 3 synthetic classes/scores preserved; 4 artifact hashes unchanged.")


if __name__ == "__main__":
    main()
