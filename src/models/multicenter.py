"""Fixed logistic-regression reference experiments, independent of deployed artifacts.

No model search, calibration, or test-driven feature selection. A is the original
Cleveland split with a newly fitted reference model; it is not a reproduction of
the original seven-model selection procedure. B is pooled; C holds out each site.
"""

import importlib.metadata
import json
import platform

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.download import MANIFEST, ROOT
from src.data.loading import get_train_test_split
from src.data.multicenter import combined_split, leave_one_site_out, model_xy
from src.data.prepare import prepare_data
from src.data.preprocessing import build_preprocessor
from src.models.evaluate import compute_classification_metrics


def evaluate_partition(train, test):
    return fit_reference(*model_xy(train), *model_xy(test))


def fit_reference(X_train, y_train, X_test, y_test):
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    metrics = compute_classification_metrics(y_test.to_numpy(), (probabilities >= .5).astype(int), probabilities)
    return {
        "train_records": len(X_train), "test_records": len(X_test),
        "metrics": metrics,
        "predictions": [{"record_id": str(i), "target": int(y), "probability": float(p)}
                        for i, y, p in zip(X_test.index, y_test, probabilities)],
    }


def run_experiments():
    cohort, _ = prepare_data()
    X_train, X_test, y_train, y_test = get_train_test_split()
    # The original CSV has a header and the same source-row order as UCI Cleveland.
    for frame in (X_train, X_test, y_train, y_test):
        frame.index = [f"cleveland:{i + 1}" for i in frame.index]
    experiments = {"A_original_cleveland_reference": fit_reference(X_train, y_train, X_test, y_test)}
    experiments["B_combined_reference"] = evaluate_partition(*combined_split(cohort))
    for site, train, test in leave_one_site_out(cohort):
        experiments[f"C_leave_out_{site}"] = evaluate_partition(train, test)
    result = {
        "protocol": "Fixed LogisticRegression, C=1, threshold=0.5; no tuning or calibration",
        "seed": 42, "python": platform.python_version(),
        "dependencies": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scikit-learn"]},
        "data_manifest": json.loads(MANIFEST.read_text()),
        "experiments": experiments,
    }
    output = ROOT / "data/reports/multicenter_reference.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved reference results to {output}")
    for name, experiment in experiments.items():
        print(f"{name}: n={experiment['test_records']}, AUC={experiment['metrics']['roc_auc']:.4f}")
    return result


if __name__ == "__main__":
    run_experiments()
