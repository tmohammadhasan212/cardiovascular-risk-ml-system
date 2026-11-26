"""Source-only feature/imputation, class-weight, calibration and threshold study."""

import importlib.metadata
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from src.config import settings
from src.data.download import ROOT
from src.data.multicenter import FEATURES, model_xy
from src.models.decision import MonotoneSigmoid, choose_threshold, mean_site_log_loss
from src.models.evaluate import compute_classification_metrics
from src.models.selection import assert_disjoint, candidate_specs, make_folds, rank_candidates, tune_candidates

PROTOCOL = ROOT / "experiments/missingness_error_reduction_v1.json"
REPORTS = ROOT / "data/reports/missingness_error_reduction_v1"
ARTIFACTS = ROOT / "models/missingness_error_reduction_v1"
STAGES = ["matched_control_native", "candidate_native", "candidate_calibrated_0.5", "candidate_calibrated_tuned_threshold"]


def digest(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_protocol():
    protocol = json.loads(PROTOCOL.read_text())
    for name in ["source_cohort", "source_partition_report"]:
        if digest(ROOT / protocol[name]) != protocol[name + "_sha256"]:
            raise ValueError(f"Frozen source input changed: {name}")
    return protocol


def source_partitions(protocol):
    cohort = pd.read_csv(ROOT / protocol["source_cohort"]).set_index("record_id", drop=False)
    split = json.loads((ROOT / protocol["source_partition_report"]).read_text())
    train, test = cohort.loc[split["train_ids"]].copy(), cohort.loc[split["test_ids"]].copy()
    if len(train) != protocol["training_records"] or len(test) != protocol["reused_source_holdout_records"]:
        raise ValueError("Frozen source sizes do not match")
    assert_disjoint(train, test)
    if set(train.index) | set(test.index) != set(cohort.index):
        raise ValueError("Frozen source membership does not cover cohort")
    return train, test


def study_preprocessor(features, strategy):
    numeric = [c for c in settings.NUMERICAL_FEATURES if c in features]
    categorical = [c for c in settings.CATEGORICAL_FEATURES if c in features]
    indicators = strategy == "median_mode_indicators"
    if strategy == "scaled_knn5_mode":
        num_steps = [("scaler", StandardScaler()),
                     ("imputer", KNNImputer(n_neighbors=5, weights="distance", keep_empty_features=True))]
    elif strategy in ["median_mode", "median_mode_indicators"]:
        num_steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=indicators)),
                     ("scaler", StandardScaler())]
    else:
        raise ValueError("Unknown frozen imputation strategy")
    cat_steps = [("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True, add_indicator=indicators)),
                 ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    return ColumnTransformer([("num", Pipeline(num_steps), numeric),
                              ("cat", Pipeline(cat_steps), categorical)], remainder="drop", verbose_feature_names_out=False)


def study_specs(protocol, memory=None):
    specs, descriptions = {}, {}
    for feature_set, features in protocol["feature_sets"].items():
        for strategy in protocol["preprocessing"]:
            for family, (pipeline, _) in candidate_specs().items():
                key = f"{feature_set}|{strategy}|{family}"
                pipeline.set_params(preprocessor=study_preprocessor(features, strategy), memory=memory)
                specs[key] = (pipeline, protocol["model_grids"][family])
                descriptions[key] = {"feature_set": feature_set, "strategy": strategy,
                                     "family": family, "effective_features": features}
    return specs, descriptions


def tune_pool(train, specs):
    folds = make_folds(train, by_site=True)
    fitted, comparison, warnings = {}, {}, []
    for variant in sorted({"|".join(key.split("|")[:2]) for key in specs}):
        group = {key: value for key, value in specs.items() if key.startswith(variant + "|")}
        models, record = tune_candidates(train, folds, group)
        fitted.update(models)
        comparison.update(record["model_comparison"])
        warnings.extend(record["warnings"])
        print(f"  searched {variant}", flush=True)
    ranking = rank_candidates(comparison)
    controls = {key: value for key, value in comparison.items() if key.startswith("all13|median_mode|")}
    if not controls:
        raise ValueError("Matched control missing from study")
    return fitted, {"selected_candidate": ranking[0], "selected_control": rank_candidates(controls)[0],
                    "ranking_by_training_cv": ranking, "model_comparison": comparison,
                    "folds": record["folds"], "warnings": warnings}


def fit_postprocessing(pipeline, train):
    """No evaluation population is accepted. Each recalibration path excludes its validation site."""
    X, y = model_xy(train)
    raw, sigmoid = np.empty(len(train)), np.empty(len(train))
    memberships = []
    for fit, val in make_folds(train, by_site=True):
        local = train.iloc[fit]
        local_X, local_y = model_xy(local)
        base = clone(pipeline).fit(local_X, local_y)
        raw[val] = base.predict_proba(X.iloc[val])[:, 1]
        inner_folds = make_folds(local, by_site=True)
        local_oof = cross_val_predict(clone(pipeline), local_X, local_y,
                                      cv=inner_folds, method="predict_proba", n_jobs=1)[:, 1]
        calibrator = MonotoneSigmoid().fit(local_oof, local_y.to_numpy())
        sigmoid[val] = calibrator.predict(raw[val])
        memberships.append({"fit_ids": local.index.tolist(), "validation_ids": train.iloc[val].index.tolist(),
                            "calibration_oof_folds": [{"fit_ids": local.iloc[a].index.tolist(),
                                                       "validation_ids": local.iloc[b].index.tolist()} for a, b in inner_folds]})
    raw_loss = mean_site_log_loss(y, raw, train.site)
    sigmoid_loss = mean_site_log_loss(y, sigmoid, train.site)
    use_sigmoid = sigmoid_loss < raw_loss - 1e-6
    chosen = sigmoid if use_sigmoid else raw
    threshold, scan = choose_threshold(y, chosen, train.site)
    calibrator = MonotoneSigmoid().fit(raw, y.to_numpy()) if use_sigmoid else None
    record = {"mode": "sigmoid" if use_sigmoid else "raw", "threshold": threshold,
              "crossfit_raw_mean_site_log_loss": raw_loss, "crossfit_sigmoid_mean_site_log_loss": sigmoid_loss,
              "sigmoid_parameters": {"slope": calibrator.slope_, "intercept": calibrator.intercept_} if calibrator else None,
              "threshold_scan": scan, "folds": memberships,
              "source_oof": [{"record_id": str(i), "site": str(site), "target": int(target),
                              "raw_probability": float(p), "sigmoid_probability": float(c), "chosen_probability": float(chosen_p)}
                             for i, site, target, p, c, chosen_p in zip(train.index, train.site, y, raw, sigmoid, chosen)]}
    return calibrator, record


def metrics(y, prediction, probability):
    result = compute_classification_metrics(np.asarray(y), np.asarray(prediction), np.asarray(probability))
    result.update(balanced_accuracy=(result["recall"] + result["specificity"]) / 2,
                  brier_score=float(brier_score_loss(y, probability)),
                  log_loss=float(log_loss(y, probability, labels=[0, 1])))
    return result


def evaluate_stages(control, candidate, calibrator, threshold, frame):
    X, y = model_xy(frame)
    raw, control_probability = candidate.predict_proba(X)[:, 1], control.predict_proba(X)[:, 1]
    calibrated = calibrator.predict(raw) if calibrator is not None else raw
    values = [(control_probability, control.predict(X)), (raw, candidate.predict(X)),
              (calibrated, calibrated >= .5), (calibrated, calibrated >= threshold)]
    evaluations = {}
    for stage, (p, prediction) in zip(STAGES, values):
        evaluations[stage] = {"metrics": metrics(y, prediction, p),
                              "predictions": [{"record_id": str(i), "site": str(site), "target": int(target),
                                               "prediction": int(pred), "probability": float(prob),
                                               "error_type": "correct" if target == pred else "FN" if target else "FP"}
                                              for i, site, target, pred, prob in zip(frame.index, frame.site, y, prediction, p)]}
    return evaluations


def fit_source(train, specs, artifacts):
    fitted, selection = tune_pool(train, specs)
    control, candidate = fitted[selection["selected_control"]], fitted[selection["selected_candidate"]]
    calibrator, post = fit_postprocessing(candidate, train)
    # Cache paths are disposable implementation details, never dependencies of saved models.
    control.set_params(memory=None)
    candidate.set_params(memory=None)
    artifacts = Path(artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump({"control": control, "candidate": candidate, "calibrator": calibrator,
                 "threshold": post["threshold"], "input_feature_columns": FEATURES}, artifacts / "bundle.joblib")
    decision = {"training_ids": train.index.tolist(), "selection": selection, "postprocessing": post,
                "protocol_sha256": digest(PROTOCOL)}
    (artifacts / "selection.json").write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
    print(f"  frozen {selection['selected_candidate']}; calibration={post['mode']}; threshold={post['threshold']:.2f}", flush=True)
    return control, candidate, calibrator, decision


def summarize_nested(folds):
    summary = {}
    for stage in STAGES:
        values = [fold["evaluations"][stage]["metrics"] for fold in folds]
        keys = [key for key in values[0] if key != "confusion_matrix"]
        summary[stage] = {key: {"mean": float(np.mean([v[key] for v in values])),
                                "std": float(np.std([v[key] for v in values]))} for key in keys}
        summary[stage]["aggregate_confusion_counts"] = {key: sum(v["confusion_matrix"][key] for v in values)
                                                         for key in ["tn", "fp", "fn", "tp"]}
    return summary


def write_reports(result, reports):
    rows, predictions = [], []
    for fold in result["nested_folds"]:
        for stage, evaluated in fold["evaluations"].items():
            m = evaluated["metrics"]
            rows.append({"population": "nested_source_site", "site": fold["site"], "stage": stage,
                         **{k: v for k, v in m.items() if k != "confusion_matrix"}, **m["confusion_matrix"]})
            predictions.extend({"population": "nested_source_site", "stage": stage, **p} for p in evaluated["predictions"])
    for stage, evaluated in result["source_holdout"].items():
        m = evaluated["metrics"]
        rows.append({"population": "reused_source_holdout", "site": "combined", "stage": stage,
                     **{k: v for k, v in m.items() if k != "confusion_matrix"}, **m["confusion_matrix"]})
        predictions.extend({"population": "reused_source_holdout", "stage": stage, **p} for p in evaluated["predictions"])
    pd.DataFrame(rows).to_csv(reports / "metrics.csv", index=False)
    frame = pd.DataFrame(predictions)
    frame.to_csv(reports / "predictions.csv", index=False)
    frame[frame.error_type != "correct"].to_csv(reports / "errors.csv", index=False)
    (reports / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["# Source-only missingness and error-reduction study", "",
             "No external records or external-performance reports are used. Selection is frozen on source training before the reused source holdout is evaluated.", "",
             f"Primary nested macro balanced-accuracy change versus matched control: {result['primary_outcome']['balanced_accuracy_difference'] * 100:+.2f} percentage points. Positive point-estimate improvement observed: {result['primary_outcome']['point_estimate_improved']}.", "",
             "## Nested source-center evaluation", "",
             "Macro averages give each of four source centers equal weight. FP/FN are sums over 734 outer-validation records. Fold SD is not a confidence interval.", "",
             "| Stage | Balanced accuracy | Accuracy | Recall | Specificity | ROC-AUC | Brier | Log loss | FP | FN |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for stage, values in result["nested_summary"].items():
        numbers = " | ".join(f"{values[k]['mean']:.4f}" for k in ["balanced_accuracy", "accuracy", "recall", "specificity", "roc_auc", "brier_score", "log_loss"])
        cm = values["aggregate_confusion_counts"]
        lines.append(f"| {stage} | {numbers} | {cm['fp']} | {cm['fn']} |")
    lines += ["", "## Final source-only choice", "", result["final_decision"]["selection"]["selected_candidate"],
              "", f"Calibration mode: {result['final_decision']['postprocessing']['mode']}; threshold: {result['final_decision']['postprocessing']['threshold']:.2f}.",
              "", "## Reused 184-record source holdout", "",
              "| Stage | Balanced accuracy | Accuracy | Recall | Specificity | ROC-AUC | Brier | Log loss | FP | FN |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for stage, evaluation in result["source_holdout"].items():
        m = evaluation["metrics"]
        numbers = " | ".join(f"{m[k]:.4f}" for k in ["balanced_accuracy", "accuracy", "recall", "specificity", "roc_auc", "brier_score", "log_loss"])
        cm = m["confusion_matrix"]
        lines.append(f"| {stage} | {numbers} | {cm['fp']} | {cm['fn']} |")
    lines += ["", "## Best source-CV family per fixed preprocessing variant", "",
              "| Variant | Family | Mean training-site CV AUC |", "| --- | --- | ---: |"]
    comparison = result["final_decision"]["selection"]["model_comparison"]
    for variant in sorted({"|".join(key.split("|")[:2]) for key in comparison}):
        ranked = rank_candidates({key: row for key, row in comparison.items() if key.startswith(variant + "|")})
        lines.append(f"| {variant.replace('|', ' / ')} | {ranked[0].split('|')[2]} | {comparison[ranked[0]]['cv_roc_auc_mean']:.4f} |")
    lines += ["", "## Interpretation boundaries", "",
              "The matched control uses the same new classifier grids, including balanced class-weight options where supported. It is not the original deployed selection procedure.",
              "These new equal-budget grids omit the deployed AdaBoost learning_rate=0.5. The deployed model is retained as a descriptive holdout reference; results do not prove that every possible missingness strategy or tuning space fails.",
              "Feature/imputation/family/parameter selection, calibration choice and threshold search are repeated entirely inside each outer training partition. Postprocessing uses source cross-fit paths; parameters are conditional on inner selection, while the outer center remains excluded from all choices.",
              "Missingness indicators may encode collection/site practices. KNN uses training-only observed-value scaling before distance-based imputation. Entirely empty training columns are retained with zero fallback.",
              "Thresholds maximize equal-site balanced accuracy, not a clinical utility function. False positives and false negatives can trade off; no simultaneous improvement is guaranteed.",
              "Calibration is selected by source cross-fit log loss; a monotone sigmoid cannot generally improve ranking and need not improve error counts. Numerical clipping/saturation can introduce ties.",
              "Four historical centers and reused source benchmarks cannot establish prospective superiority, calibration transfer, or clinical validity. A larger search can overfit source validation even with nested assessment.",
              "The 303-record external cohort is not read or re-evaluated. No new training patients are created, no source cohorts or old reports are rewritten, and no candidate is promoted to the dashboard."]
    (reports / "report.md").write_text("\n".join(lines) + "\n")


def run_study(reports=REPORTS, artifacts=ARTIFACTS):
    protocol = load_protocol()
    train, test = source_partitions(protocol)
    reports, artifacts = Path(reports), Path(artifacts)
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    (reports / "frozen_protocol.json").write_bytes(PROTOCOL.read_bytes())
    folds = []
    with TemporaryDirectory(prefix="cardio-missingness-") as cache, threadpool_limits(limits=1):
        memory = joblib.Memory(cache, verbose=0)
        for i, (fit, val) in enumerate(make_folds(train, by_site=True), 1):
            outer_train, outer_test = train.iloc[fit], train.iloc[val]
            specs, descriptions = study_specs(protocol, memory)
            print(f"Outer source fold {i}/4 ({outer_test.site.iloc[0]})", flush=True)
            control, candidate, calibrator, decision = fit_source(outer_train, specs, artifacts / f"outer_{i}")
            evaluation = evaluate_stages(control, candidate, calibrator, decision["postprocessing"]["threshold"], outer_test)
            folds.append({"site": str(outer_test.site.iloc[0]), "training_ids": outer_train.index.tolist(),
                          "validation_ids": outer_test.index.tolist(), "decision": decision, "evaluations": evaluation})
        print("Final training-only selection", flush=True)
        specs, descriptions = study_specs(protocol, memory)
        control, candidate, calibrator, decision = fit_source(train, specs, artifacts / "final")
        frozen_hash = digest(artifacts / "final/selection.json")
        evaluation = evaluate_stages(control, candidate, calibrator, decision["postprocessing"]["threshold"], test)
        deployed = joblib.load(settings.MODEL_PATH)
        X, y = model_xy(test)
        p, pred = deployed.predict_proba(X)[:, 1], deployed.predict(X)
        evaluation["deployed_reference"] = {"metrics": metrics(y, pred, p),
                                            "predictions": [{"record_id": str(idx), "site": str(site), "target": int(t),
                                                             "prediction": int(v), "probability": float(score),
                                                             "error_type": "correct" if t == v else "FN" if t else "FP"}
                                                            for idx, site, t, v, score in zip(test.index, test.site, y, pred, p)]}
        assert frozen_hash == digest(artifacts / "final/selection.json")
    result = {"protocol": protocol, "training_ids": train.index.tolist(), "holdout_ids": test.index.tolist(),
              "candidate_descriptions": descriptions, "nested_folds": folds, "nested_summary": summarize_nested(folds),
              "final_decision": decision, "source_holdout": evaluation,
              "provenance": {"protocol_sha256": digest(PROTOCOL), "final_selection_sha256": frozen_hash,
                             "deployed_reference_sha256": digest(settings.MODEL_PATH), "python": platform.python_version(),
                             "source_hashes": {str(path.relative_to(ROOT)): digest(path) for path in [Path(__file__), ROOT / "src/models/decision.py", ROOT / "src/models/selection.py", ROOT / "src/models/train.py", ROOT / "src/data/preprocessing.py", ROOT / "src/data/multicenter.py"]},
                             "dependencies": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]}}}
    difference = result["nested_summary"][STAGES[-1]]["balanced_accuracy"]["mean"] - result["nested_summary"][STAGES[0]]["balanced_accuracy"]["mean"]
    result["primary_outcome"] = {"balanced_accuracy_difference": difference,
                                 "point_estimate_improved": difference > 0,
                                 "promotion_status": "not_promoted_research_only"}
    write_reports(result, reports)
    print(f"Saved source-only study to {reports}", flush=True)
    return result


if __name__ == "__main__":
    run_study()
