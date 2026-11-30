"""Frozen three-feature, source-selected exploratory external assessment.

Never pools external records, retunes on external labels, or changes serving.
See experiments/shared_features_external_v1.json for the pre-evaluation rules.
"""

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.data.download import ROOT
from src.data.external import load_zali
from src.data.multicenter import harmonize, load_multicenter, model_xy, prepare_cohort
from src.data.preprocessing import build_preprocessor
from src.models.selection import candidate_specs, evaluate_model, make_folds, nested_selection_cv, tune_candidates

FEATURES = ["age", "sex", "fbs"]
PROTOCOL = ROOT / "experiments/shared_features_external_v1.json"
REPORT_DIR = ROOT / "data/reports/shared_features_external_v1"
ARTIFACT_DIR = ROOT / "models/shared_features_external_v1"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_protocol():
    protocol = json.loads(PROTOCOL.read_text())
    if protocol["features"] != FEATURES:
        raise ValueError("Unexpected frozen feature protocol")
    for key in ["source_partition_report", "source_cohort", "external_manifest"]:
        if digest(ROOT / protocol[key]) != protocol[f"{key}_sha256"]:
            raise ValueError(f"Frozen protocol input changed: {key}")
    return protocol


def source_partitions(protocol):
    cohort, _ = prepare_cohort(harmonize(load_multicenter())[0])
    frozen = pd.read_csv(ROOT / protocol["source_cohort"]).set_index("record_id", drop=False)
    columns = FEATURES + ["target", "site"]
    try:
        pd.testing.assert_frame_equal(cohort.loc[frozen.index, columns], frozen[columns],
                                      check_dtype=False, check_exact=True)
    except (AssertionError, KeyError) as exc:
        raise ValueError("Reconstructed source differs from frozen cohort inputs") from exc
    split = json.loads((ROOT / protocol["source_partition_report"]).read_text())
    train_ids, test_ids = split["train_ids"], split["test_ids"]
    if set(train_ids) & set(test_ids) or set(train_ids) | set(test_ids) != set(cohort.index):
        raise ValueError("Source membership does not match frozen cohort")
    train, test = cohort.loc[train_ids].copy(), cohort.loc[test_ids].copy()
    if len(train) != protocol["source_training_records"] or len(test) != protocol["source_test_records"]:
        raise ValueError("Source partition size mismatch")
    return train, test


def shared_specs():
    specs = candidate_specs()
    for pipe, _ in specs.values():
        pipe.set_params(preprocessor=build_preprocessor(numerical_features=["age"], categorical_features=["sex", "fbs"]))
    return specs


def fit_and_freeze(train, reports, artifacts, specs=None):
    """No external frame or labels are accepted here. Persist selection before evaluation."""
    reports, artifacts = Path(reports), Path(artifacts)
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    specs = shared_specs() if specs is None else specs
    nested = nested_selection_cv(train, specs=specs, feature_columns=FEATURES, outer_by_site=True)
    fitted, selection = tune_candidates(train, make_folds(train, by_site=True), specs, feature_columns=FEATURES)
    selected = selection["selected_model"]
    decision = {"features": FEATURES, "training_ids": train.index.tolist(),
                "selection": selection, "protocol_sha256": digest(PROTOCOL)}
    joblib.dump(fitted[selected], artifacts / "selected_model.joblib")
    joblib.dump(fitted, artifacts / "all_source_models.joblib")
    (artifacts / "selection.json").write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
    (reports / "source_nested_selection.json").write_text(json.dumps(nested, indent=2, allow_nan=False) + "\n")
    (reports / "frozen_protocol.json").write_bytes(PROTOCOL.read_bytes())
    print(f"Frozen source-only selection: {selected}", flush=True)
    return fitted[selected], decision, nested


def bootstrap_intervals(y, predicted, probability, replicates=2000, seed=42):
    """Conditional row uncertainty with both original class counts retained per replicate."""
    y, predicted, probability = np.asarray(y), np.asarray(predicted), np.asarray(probability)
    negative, positive = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    if not len(negative) or not len(positive) or replicates < 1:
        raise ValueError("Bootstrap requires both classes and positive replicates")
    rng = np.random.default_rng(seed)
    metrics = {key: [] for key in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]}
    for _ in range(replicates):
        idx = np.concatenate([rng.choice(negative, len(negative), replace=True),
                              rng.choice(positive, len(positive), replace=True)])
        truth, pred = y[idx], predicted[idx]
        tn = int(((truth == 0) & (pred == 0)).sum())
        fp = int(((truth == 0) & (pred == 1)).sum())
        fn = int(((truth == 1) & (pred == 0)).sum())
        tp = int(((truth == 1) & (pred == 1)).sum())
        values = {"accuracy": (tp + tn) / len(idx), "precision": tp / (tp + fp) if tp + fp else 0.,
                  "recall": tp / (tp + fn), "specificity": tn / (tn + fp),
                  "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                  "roc_auc": roc_auc_score(truth, probability[idx])}
        for key, value in values.items():
            metrics[key].append(value)
    return {key: {"lower": float(np.quantile(values, .025)), "upper": float(np.quantile(values, .975))}
            for key, values in metrics.items()}


def evaluate_frozen(pipeline, frame, bootstrap_replicates):
    result = evaluate_model(pipeline, frame, feature_columns=FEATURES)
    X, y = model_xy(frame, FEATURES)
    result["confidence_intervals_95"] = bootstrap_intervals(
        y.to_numpy(), pipeline.predict(X), pipeline.predict_proba(X)[:, 1], replicates=bootstrap_replicates)
    return result


def feature_summary(frame):
    X, _ = model_xy(frame, FEATURES)
    return {"records": len(frame), "class_counts": {str(k): int(v) for k, v in frame.target.value_counts().sort_index().items()},
            "missing_counts": X.isna().sum().to_dict(),
            "age_summary": json.loads(X[["age"]].describe().to_json())["age"],
            "sex_counts": {str(k): int(v) for k, v in X.sex.value_counts(dropna=False).items()},
            "fbs_counts": {str(k): int(v) for k, v in X.fbs.value_counts(dropna=False).items()}}


def write_reports(result, reports):
    rows, predictions = [], []
    for population in ["source_holdout", "external"]:
        for name, evaluation in result["evaluations"][population].items():
            m = evaluation["metrics"]
            rows.append({"population": population, "model": name,
                         **{k: v for k, v in m.items() if k != "confusion_matrix"}, **m["confusion_matrix"]})
            predictions.extend({"population": population, "model": name, **row} for row in evaluation["predictions"])
    pd.DataFrame(rows).to_csv(reports / "metrics.csv", index=False)
    predicted = pd.DataFrame(predictions)
    predicted.to_csv(reports / "predictions.csv", index=False)
    predicted[predicted.error_type != "correct"].to_csv(reports / "errors.csv", index=False)
    (reports / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    selected = result["selected_model"]
    lines = ["# Three-feature exploratory external assessment", "",
             f"Source-only selected model: **{selected}**. Inputs: age, sex, fbs. Fitted on 734 source training records.",
             "This is a new reduced-feature research model; it is not the deployed 13-feature AdaBoost model.", "",
             "## Source-only family comparison", "",
             "Ranking uses unweighted mean held-out-source-site AUC, before external performance is computed.", "",
             "| Family | Source CV AUC | Fold SD | Selected parameters |", "| --- | ---: | ---: | --- |"]
    for name in result["source_selection"]["ranking_by_training_cv"]:
        item = result["source_selection"]["model_comparison"][name]
        lines.append(f"| {name} | {item['cv_roc_auc_mean']:.4f} | {item['cv_roc_auc_std']:.4f} | {json.dumps(item['best_params'])} |")
    nested = result["source_nested_summary"]["roc_auc"]
    lines += ["", f"Nested source-site selection AUC: {nested['mean']:.4f} ± {nested['std']:.4f} (four outer source centers, fold SD).",
              "", "## Frozen-model evaluation", "",
              "| Population | Model | N | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        values = " | ".join(f"{row[k]:.4f}" for k in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"])
        n = 303 if row["population"] == "external" else 184
        lines.append(f"| {row['population']} | {row['model']} | {n} | {values} |")
    lines += ["", "## External uncertainty and errors", "",
              "Class-stratified bootstrap percentile intervals, fixed fitted model, 2,000 replicates and seed 42. Conditional on these class counts; not site-level or model-selection uncertainty.", "",
              "| Model | Metric | Lower 95% | Upper 95% |", "| --- | --- | ---: | ---: |"]
    for name, evaluation in result["evaluations"]["external"].items():
        for metric, bounds in evaluation["confidence_intervals_95"].items():
            lines.append(f"| {name} | {metric} | {bounds['lower']:.4f} | {bounds['upper']:.4f} |")
    cm = result["evaluations"]["external"][selected]["metrics"]["confusion_matrix"]
    lines += ["", f"Selected-model external confusion counts: TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}.",
              "Every prediction and error is in predictions.csv and errors.csv, with its population, source ID and evaluated model.",
              "", "## Limits", "",
              "Only age, sex, and binary fasting glucose are harmonized. BP and nine unavailable predictors are excluded, not fabricated or imputed into the active model.",
              "Source targets and external CAD labels differ in the documented >=50% versus >50% boundary. Exact-boundary compatibility is unresolved; interpret this as exploratory cross-cohort transportability.",
              "Source provenance differs, but patient-level independence cannot be proven without common identifiers. Matching short feature signatures are retained and are not evidence of duplicate patients.",
              "External schema and class counts were audited previously. External performance, labels, and thresholds did not participate in source tuning, calibration, or family selection.",
              "The source holdout was reused in prior research. External metrics do not validate the deployed 13-feature model or establish clinical utility. Accuracy must be considered alongside the source-trained prevalence baseline and class imbalance.",
              "No external records are pooled into training, no probability calibration or threshold optimization is performed, and no new model is promoted to the API.",
              "Protocol and source selection were persisted before external evaluation. Source/data/dependency hashes, memberships, all grids and warnings are retained in the JSON artifacts."]
    (reports / "report.md").write_text("\n".join(lines) + "\n")


def run_experiment(reports=REPORT_DIR, artifacts=ARTIFACT_DIR):
    protocol = load_protocol()
    train, source_test = source_partitions(protocol)
    reports, artifacts = Path(reports), Path(artifacts)
    with threadpool_limits(limits=1):
        pipeline, decision, nested = fit_and_freeze(train, reports, artifacts)
        selection_digest = digest(artifacts / "selection.json")
        model_digest = digest(artifacts / "selected_model.joblib")
        # Loading external labels occurs only after source fitting/selection are frozen.
        _, external = load_zali()
        external = external.set_index("record_id", drop=False)
        if len(external) != protocol["external_records"] or set(external.index) & (set(train.index) | set(source_test.index)):
            raise ValueError("External membership/size does not match protocol")
        X_train, y_train = model_xy(train, FEATURES)
        baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)
        joblib.dump(baseline, artifacts / "prior_baseline.joblib")
        evaluations = {}
        for name, frame in [("source_holdout", source_test), ("external", external)]:
            evaluations[name] = {
                decision["selection"]["selected_model"]: evaluate_frozen(pipeline, frame, protocol["uncertainty"]["replicates"]),
                "Source prior baseline": evaluate_frozen(baseline, frame, protocol["uncertainty"]["replicates"]),
            }
            print(f"{name}: AUC={evaluations[name][decision['selection']['selected_model']]['metrics']['roc_auc']:.4f}", flush=True)
        if selection_digest != digest(artifacts / "selection.json") or model_digest != digest(artifacts / "selected_model.joblib"):
            raise ValueError("Frozen selection/model changed during external evaluation")
    result = {"protocol": protocol, "selected_model": decision["selection"]["selected_model"],
              "features": FEATURES, "training_ids": train.index.tolist(),
              "source_test_ids": source_test.index.tolist(), "external_test_ids": external.index.tolist(),
              "source_selection": decision["selection"], "source_nested_summary": nested["summary"],
              "evaluations": evaluations,
              "populations": {"source_train": feature_summary(train), "source_holdout": feature_summary(source_test),
                              "external": feature_summary(external)},
              "provenance": {"protocol_sha256": digest(PROTOCOL), "selection_sha256": selection_digest,
                             "model_sha256": model_digest, "python": platform.python_version(),
                             "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / "src/models/selection.py", ROOT / "src/models/train.py", ROOT / "src/models/evaluate.py", ROOT / "src/data/multicenter.py", ROOT / "src/data/preprocessing.py", ROOT / "src/data/external.py"]},
                             "dependencies": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scikit-learn", "openpyxl", "joblib"]}}}
    write_reports(result, reports)
    print(f"Saved separate external-validation reports to {reports}", flush=True)
    return result


if __name__ == "__main__":
    run_experiment()
