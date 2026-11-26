"""Training-only selection of seven model families for multi-center experiments."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.data.download import MANIFEST, ROOT
from src.data.multicenter import FEATURES, combined_split, feature_keys, leave_one_site_out, model_xy
from src.data.prepare import prepare_data
from src.data.preprocessing import build_preprocessor
from src.models.evaluate import (
    compute_classification_metrics, compute_pr_curve_data, compute_roc_curve_data,
)
from src.models.train import get_candidate_models

SEED = 42
REPORT_DIR = ROOT / "data/reports/model_selection"
ARTIFACT_DIR = ROOT / "models/multicenter"


def candidate_specs():
    """Four prespecified configurations per family; every family is tuned."""
    models = get_candidate_models(SEED)
    models["Logistic Regression"].set_params(max_iter=2000)
    grids = {
        "Logistic Regression": {"classifier__C": [.01, .1, 1., 10.]},
        "K-Nearest Neighbors": {"classifier__n_neighbors": [3, 5, 11, 21]},
        "Decision Tree": {"classifier__max_depth": [2, 4, 6, None]},
        "Random Forest": {"classifier__max_depth": [3, 6, 10, None]},
        "Support Vector Machine": {"classifier__C": [.01, .1, 1., 10.]},
        "AdaBoost": {"classifier__learning_rate": [.01, .1, .5, 1.]},
        "Gradient Boosting": {"classifier__learning_rate": [.01, .05, .1, .2]},
    }
    return {name: (Pipeline([("preprocessor", build_preprocessor()),
                             ("classifier", model)]), grids[name])
            for name, model in models.items()}


def make_folds(train, by_site=False, n_splits=3):
    """Return explicit reusable positions, used unchanged for every candidate."""
    X, y = model_xy(train)
    if by_site:
        folds = list(LeaveOneGroupOut().split(X, y, groups=train["site"]))
    else:
        folds = list(StratifiedKFold(n_splits=n_splits, shuffle=True,
                                    random_state=SEED).split(X, y))
    if len(folds) < 2:
        raise ValueError("At least two validation folds are required")
    for fit, validation in folds:
        if y.iloc[fit].nunique() != 2 or y.iloc[validation].nunique() != 2:
            raise ValueError("Both classes are required in each fit/validation partition")
        assert_disjoint(train.iloc[fit], train.iloc[validation])
    return folds


def assert_disjoint(train, test):
    if set(train.index) & set(test.index):
        raise ValueError("Record overlap across partitions")
    if set(feature_keys(train)) & set(feature_keys(test)):
        raise ValueError("Exact feature overlap across partitions")


def rank_candidates(comparison):
    # Stable family-name tie break. No test metrics participate in selection.
    return sorted(comparison, key=lambda name: (-comparison[name]["cv_roc_auc_mean"], name))


def tune_candidates(train, folds, specs=None, feature_columns=None):
    """Only training data enter this function; validation preprocessing stays in Pipeline."""
    specs = candidate_specs() if specs is None else specs
    X, y = model_xy(train, feature_columns)
    fitted, comparison, caught_warnings = {}, {}, []
    scoring = {m: m for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]}
    for name, (pipeline, grid) in specs.items():
        search = GridSearchCV(pipeline, grid, cv=folds, scoring=scoring,
                              refit="roc_auc", n_jobs=1, error_score="raise")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            search.fit(X, y)
        caught_warnings.extend({"model": name, "category": w.category.__name__,
                                "message": str(w.message)} for w in caught)
        best = search.best_index_
        comparison[name] = {
            "best_params": search.best_params_,
            "configurations": [],
        }
        for metric in scoring:
            comparison[name][f"cv_{metric}_mean"] = float(search.cv_results_[f"mean_test_{metric}"][best])
            comparison[name][f"cv_{metric}_std"] = float(search.cv_results_[f"std_test_{metric}"][best])
        for i, params in enumerate(search.cv_results_["params"]):
            comparison[name]["configurations"].append({
                "params": params,
                "fold_roc_auc": [float(search.cv_results_[f"split{j}_test_roc_auc"][i])
                                 for j in range(len(folds))],
                "mean_roc_auc": float(search.cv_results_["mean_test_roc_auc"][i]),
            })
        if not np.isfinite(comparison[name]["cv_roc_auc_mean"]):
            raise ValueError(f"Non-finite CV result for {name}")
        fitted[name] = search.best_estimator_
    ranked = rank_candidates(comparison)
    record = {
        "selected_model": ranked[0], "ranking_by_training_cv": ranked,
        "model_comparison": comparison,
        "folds": [{"train_ids": train.iloc[fit].index.tolist(),
                   "validation_ids": train.iloc[val].index.tolist()} for fit, val in folds],
        "warnings": [dict(t) for t in {tuple(w.items()) for w in caught_warnings}],
    }
    record["warnings"].sort(key=lambda w: (w["model"], w["category"], w["message"]))
    return fitted, record


def evaluate_model(pipeline, frame, feature_columns=None):
    X, y = model_xy(frame, feature_columns)
    prob = pipeline.predict_proba(X)[:, 1]
    # Use the classifier decision rule (SVC.predict can differ from probability >= .5).
    predicted = pipeline.predict(X).astype(int)
    metrics = compute_classification_metrics(y.to_numpy(), predicted, prob)
    predictions = [{"record_id": str(i), "site": str(site), "target": int(target),
                    "prediction": int(pred), "probability": float(p),
                    "error_type": ("FN" if target else "FP") if pred != target else "correct"}
                   for i, site, target, pred, p in zip(frame.index, frame.site, y, predicted, prob)]
    return {"metrics": metrics, "roc_curve": compute_roc_curve_data(y.to_numpy(), prob),
            "pr_curve": compute_pr_curve_data(y.to_numpy(), prob), "predictions": predictions}


def nested_selection_cv(train, specs=None, outer_splits=5, feature_columns=None, outer_by_site=False):
    """Estimate the whole family/parameter selection procedure on training only."""
    results = []
    outer_folds = make_folds(train, by_site=outer_by_site, n_splits=outer_splits)
    for i, (fit, val) in enumerate(outer_folds, 1):
        inner_train, outer_test = train.iloc[fit], train.iloc[val]
        fitted, selection = tune_candidates(inner_train, make_folds(inner_train, by_site=outer_by_site), specs, feature_columns)
        selected = selection["selected_model"]
        evaluation = evaluate_model(fitted[selected], outer_test, feature_columns)
        results.append({"outer_fold": i, "selection": selection,
                        "outer_train_ids": inner_train.index.tolist(),
                        "outer_test_ids": outer_test.index.tolist(), "evaluation": evaluation})
        print(f"Nested fold {i}/{len(outer_folds)}: {selected}, AUC={evaluation['metrics']['roc_auc']:.4f}", flush=True)
    summary = {metric: {"mean": float(np.mean([r["evaluation"]["metrics"][metric] for r in results])),
                        "std": float(np.std([r["evaluation"]["metrics"][metric] for r in results]))}
               for metric in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]}
    return {"folds": results, "summary": summary}


def run_partition(name, train, test, reports, artifacts, by_site=False, nested=False):
    assert_disjoint(train, test)
    nested_result = nested_selection_cv(train) if nested else None
    fitted, selection = tune_candidates(train, make_folds(train, by_site=by_site))
    selected = selection["selected_model"]
    # Persist the training-only decision before any outer-test evaluation.
    partition_dir = artifacts / name
    partition_dir.mkdir(parents=True, exist_ok=True)
    decision = {"train_ids": train.index.tolist(), **selection}
    (partition_dir / "selection.json").write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
    joblib.dump(fitted[selected], partition_dir / "best_model.joblib")
    evaluations = {}
    for model, pipeline in fitted.items():
        evaluations[model] = {"train_metrics": evaluate_model(pipeline, train)["metrics"],
                              "test": evaluate_model(pipeline, test)}
    result = {"train_records": len(train), "test_records": len(test),
              "train_ids": train.index.tolist(), "test_ids": test.index.tolist(),
              "inner_protocol": "leave-one-training-site-out" if by_site else "stratified 3-fold",
              "selection": selection, "nested_selection_cv": nested_result, "models": evaluations}
    (reports / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    joblib.dump(fitted, partition_dir / "all_models.joblib")
    print(f"{name}: selected {selected}, test AUC={evaluations[selected]['test']['metrics']['roc_auc']:.4f}", flush=True)
    return result


def write_summary(results, reports):
    lines = ["# Multi-center seven-model comparison", "",
             "Selection uses training validation ROC-AUC. Test scores below are descriptive, never selection inputs.", "",
             "## Selected models", "", "| Partition | Selected model | Training CV AUC | Test Accuracy | Test ROC-AUC |",
             "| --- | --- | ---: | ---: | ---: |"]
    flat, errors, predictions = [], [], []
    for partition, result in results.items():
        selected = result["selection"]["selected_model"]
        cv = result["selection"]["model_comparison"][selected]["cv_roc_auc_mean"]
        metrics = result["models"][selected]["test"]["metrics"]
        lines.append(f"| {partition} | {selected} | {cv:.4f} | {metrics['accuracy']:.4f} | {metrics['roc_auc']:.4f} |")
        for model in result["selection"]["ranking_by_training_cv"]:
            run = result["models"][model]
            test = run["test"]["metrics"]
            flat.append({"partition": partition, "model": model, "selected": model == selected,
                         **{k: v for k, v in result["selection"]["model_comparison"][model].items() if k.startswith("cv_")},
                         **{f"test_{k}": v for k, v in test.items() if k != "confusion_matrix"},
                         **test["confusion_matrix"],
                         "train_accuracy": run["train_metrics"]["accuracy"],
                         "train_roc_auc": run["train_metrics"]["roc_auc"]})
            for row in run["test"]["predictions"]:
                record = {"partition": partition, "model": model, "selected": model == selected, **row}
                predictions.append(record)
                if row["error_type"] != "correct":
                    errors.append(record)
    nested = results["combined"]["nested_selection_cv"]["summary"]["roc_auc"]
    lines += ["", f"Combined training-only nested 5x3 selection ROC-AUC: {nested['mean']:.4f} ± {nested['std']:.4f} (fold SD, not a confidence interval)."]
    for partition, result in results.items():
        lines += ["", f"## {partition}", "", f"Train: {result['train_records']}; test: {result['test_records']}.", "",
                  "| Model (ranked by training CV) | CV AUC | Accuracy | Precision | Recall | Specificity | F1 | AUC | TN/FP/FN/TP |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        for model in result["selection"]["ranking_by_training_cv"]:
            cv = result["selection"]["model_comparison"][model]["cv_roc_auc_mean"]
            m = result["models"][model]["test"]["metrics"]
            values = " | ".join(f"{m[k]:.4f}" for k in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"])
            cm = "/".join(str(m["confusion_matrix"][k]) for k in ["tn", "fp", "fn", "tp"])
            lines.append(f"| {model} | {cv:.4f} | {values} | {cm} |")
    lines += ["", "## Interpretation and limits", "",
              "Each family searches four prespecified parameter combinations on identical inner folds. Equal configuration counts do not guarantee equal optimization difficulty or exhaustive tuning.",
              "Combined tuning mixes sites within stratified folds. Held-out-site tuning instead leaves out each remaining training site in turn; the outer site is absent from both fitting and tuning.",
              "All seven tuned models are evaluated only after freezing training-CV selection. Do not choose a replacement winner by comparing the displayed outer-test scores.",
              "Nested estimates include model-family selection. Inner winning CV scores are optimistic and are not final generalization estimates.",
              "Outer holdouts were previously evaluated by the fixed reference experiments; they are reused research benchmarks, not a new prospective validation dataset.",
              "SVC uses its native class decision rule; its internal probability estimation is not a separately validated calibration procedure. Other classifiers also use their native prediction rules. No threshold search is performed.",
              "Data remain small, historical, imbalanced, and heavily missing outside Cleveland. No clinical validity or statistical superiority is established.",
              "The combined selected artifact is fitted on the 734 training rows; it is not refitted on the test rows. Site artifacts use only their own training sites.",
              "The existing API/dashboard still serves the original model. New artifacts require UCI input codes and an explicit input-schema migration before deployment.",
              "See metrics.csv, predictions.csv, errors.csv, partition JSONs (all configurations, folds, warnings, ROC/PR curves), and run_manifest.json for reproducibility."]
    (reports / "comparison.md").write_text("\n".join(lines) + "\n")
    pd.DataFrame(flat).to_csv(reports / "metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(reports / "predictions.csv", index=False)
    pd.DataFrame(errors, columns=list(predictions[0])).to_csv(reports / "errors.csv", index=False)


def run_training(reports=REPORT_DIR, artifacts=ARTIFACT_DIR):
    reports, artifacts = Path(reports), Path(artifacts)
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    cohort, _ = prepare_data()
    results = {}
    with threadpool_limits(limits=1):
        results["combined"] = run_partition("combined", *combined_split(cohort), reports, artifacts, nested=True)
        for site, train, test in leave_one_site_out(cohort):
            name = f"leave_out_{site}"
            results[name] = run_partition(name, train, test, reports, artifacts, by_site=True)
    source_files = [Path(__file__), ROOT / "src/models/train.py", ROOT / "src/data/preprocessing.py",
                    ROOT / "src/data/multicenter.py", ROOT / "src/models/evaluate.py"]
    manifest = {"seed": SEED, "python": platform.python_version(),
                "selection_metric": "mean inner validation ROC-AUC; alphabetical family tie break",
                "inner_folds": 3, "combined_nested_outer_folds": 5,
                "configurations_per_family": 4,
                "data_manifest": json.loads(MANIFEST.read_text()),
                "cohort_sha256": hashlib.sha256((ROOT / "data/processed/heart_disease_multicenter.csv").read_bytes()).hexdigest(),
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
                "dependencies": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]}}
    (reports / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    write_summary(results, reports)
    combined = results["combined"]
    selected = combined["selection"]["selected_model"]
    metadata = {"model_name": selected, "model_version": "multicenter-research-1",
                "features": FEATURES, "training_samples": combined["train_records"],
                "test_samples": combined["test_records"],
                "best_hyperparameters": combined["selection"]["model_comparison"][selected]["best_params"],
                "test_metrics": combined["models"][selected]["test"]["metrics"],
                "model_comparison": combined["selection"]["model_comparison"],
                "nested_selection_summary": combined["nested_selection_cv"]["summary"],
                "input_encoding": "UCI cp=1..4, slope=1..3, thal=3/6/7",
                "deployment_status": "research artifact, not served by API", "provenance": manifest}
    (artifacts / "model_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(f"Saved all reports to {reports}", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run_training()
