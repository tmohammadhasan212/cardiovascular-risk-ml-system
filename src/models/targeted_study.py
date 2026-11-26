"""Frozen, source-only joint model/threshold selection around the incumbent."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from src.config import settings
from src.data.multicenter import model_xy
from src.models.error_audit import REPORTS, error_slices, prediction_rows
from src.models.missingness_study import ROOT, digest, metrics, source_partitions, study_preprocessor
from src.models.selection import assert_disjoint, make_folds

PROTOCOL = ROOT / "experiments/targeted_error_reduction_v1.json"
ARTIFACTS = ROOT / "models/targeted_error_reduction_v1"


def load_protocol():
    protocol = json.loads(PROTOCOL.read_text())
    for key in ["source_cohort", "source_partition_report", "source_audit", "active_model"]:
        path_key = "active_model_path" if key == "active_model" else key
        if digest(ROOT / protocol[path_key]) != protocol[key + "_sha256"]:
            raise ValueError(f"Pinned input changed: {key}")
    return protocol


def candidate_templates(protocol, memory=None):
    result = {}
    for config in protocol["candidates"]:
        def ada():
            return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=config["max_depth"]),
                                      learning_rate=config["learning_rate"],
                                      n_estimators=config["n_estimators"], random_state=protocol["seed"])

        def logistic():
            weight = {"none": None, "balanced": "balanced", "positive_1.5": {0: 1., 1: 1.5}}[config["class_weight"]]
            return LogisticRegression(C=config["C"], class_weight=weight, max_iter=2000, random_state=protocol["seed"])

        if config["family"] == "AdaBoost":
            classifier = ada()
        elif config["family"] == "Logistic Regression":
            classifier = logistic()
        elif config["family"] == "Soft voting":
            classifier = VotingClassifier([("ada", ada()), ("logistic", logistic())], voting="soft",
                                           weights=[config["ada_weight"], 1 - config["ada_weight"]], n_jobs=1)
        else:
            raise ValueError("Unknown frozen model family")
        result[config["key"]] = Pipeline([
            ("preprocessor", study_preprocessor(protocol["features"], config["preprocessing"])),
            ("classifier", classifier)], memory=memory)
    if protocol["reference_key"] not in result or len(result) != len(protocol["candidates"]):
        raise ValueError("Missing reference or duplicate candidate keys")
    return result


def site_scores(y, prediction, probability, sites):
    y, prediction, probability, sites = map(np.asarray, [y, prediction, probability, sites])
    per_site = []
    for site in sorted(set(sites)):
        index = sites == site
        target, pred = y[index], prediction[index]
        if set(target) != {0, 1}:
            raise ValueError("Both classes required at every scoring site")
        recall = float(np.mean(pred[target == 1] == 1))
        specificity = float(np.mean(pred[target == 0] == 0))
        per_site.append({"site": str(site), "accuracy": float(np.mean(target == pred)), "recall": recall,
                         "specificity": specificity, "balanced_accuracy": (recall + specificity) / 2,
                         "roc_auc": float(roc_auc_score(target, probability[index]))})
    return {"macro": {key: float(np.mean([r[key] for r in per_site])) for key in per_site[0] if key != "site"},
            "per_site": per_site, "fp": int(np.sum((y == 0) & (prediction == 1))),
            "fn": int(np.sum((y == 1) & (prediction == 0)))}


def select_pair(rows, reference_key):
    feasible = [row for row in rows if row["feasible"]]
    if not feasible:
        raise ValueError("Reference must be feasible")
    # Sequential tolerance ties keep the ordering explicit and deterministic.
    for metric in ["balanced_accuracy", "recall", "roc_auc"]:
        best = max(row["scores"]["macro"][metric] for row in feasible)
        feasible = [row for row in feasible if best - row["scores"]["macro"][metric] <= 1e-12]
    return min(feasible, key=lambda row: (round(abs(row["threshold"] - .5), 10),
                                          row["candidate"] != reference_key, row["candidate"], row["threshold"]))


def decision_prediction(pipeline, key, threshold, reference_key, X, probability):
    # Preserve the incumbent's native tie behavior when it is the fallback.
    return pipeline.predict(X).astype(int) if key == reference_key and threshold == .5 else (probability >= threshold).astype(int)


def select_on_source(train, protocol, templates):
    """Only source training is accepted; joint choices use held-out-site OOF scores."""
    X, y = model_xy(train)
    folds = make_folds(train, by_site=True)
    oof, reference_native = {}, np.empty(len(train), dtype=int)
    for key, template in templates.items():
        probability = np.empty(len(train))
        for fit, val in folds:
            fitted = clone(template).fit(X.iloc[fit], y.iloc[fit])
            probability[val] = fitted.predict_proba(X.iloc[val])[:, 1]
            if key == protocol["reference_key"]:
                reference_native[val] = fitted.predict(X.iloc[val])
        oof[key] = probability
    reference = site_scores(y, reference_native, oof[protocol["reference_key"]], train.site)
    rows = []
    limits = protocol["selection_constraints"]
    for key, probability in oof.items():
        for threshold in protocol["thresholds"]:
            predicted = reference_native if key == protocol["reference_key"] and threshold == .5 else probability >= threshold
            score = site_scores(y, predicted, probability, train.site)
            deltas = {k: score["macro"][k] - reference["macro"][k] for k in reference["macro"]}
            feasible = all(deltas[metric] >= limits[limit] - 1e-12 for metric, limit in [
                ("recall", "minimum_macro_recall_delta"), ("specificity", "minimum_macro_specificity_delta"),
                ("accuracy", "minimum_macro_accuracy_delta")])
            rows.append({"candidate": key, "threshold": threshold, "scores": score,
                         "deltas_vs_reference": deltas, "feasible": bool(feasible)})
    chosen = select_pair(rows, protocol["reference_key"])
    print(f"  selected {chosen['candidate']} @ {chosen['threshold']:.2f}; {sum(r['feasible'] for r in rows)}/{len(rows)} feasible pairs", flush=True)
    decision = {"protocol_sha256": digest(PROTOCOL), "training_ids": train.index.tolist(),
                "folds": [{"fit_ids": train.iloc[a].index.tolist(), "validation_ids": train.iloc[b].index.tolist()} for a, b in folds],
                "reference_oof_scores": reference, "selected": chosen, "scan": rows}
    scores = pd.DataFrame({"record_id": train.index, "site": train.site.to_numpy(), "target": y.to_numpy(),
                           "reference_native_prediction": reference_native, **oof})
    return decision, scores


def fit_and_freeze(train, protocol, templates, directory):
    decision, oof = select_on_source(train, protocol, templates)
    X, y = model_xy(train)
    chosen = decision["selected"]
    candidate = clone(templates[chosen["candidate"]]).fit(X, y)
    reference = clone(templates[protocol["reference_key"]]).fit(X, y)
    candidate.set_params(memory=None)
    reference.set_params(memory=None)
    bundle = {"candidate": candidate, "reference": reference, "candidate_key": chosen["candidate"],
              "reference_key": protocol["reference_key"], "threshold": chosen["threshold"],
              "input_feature_columns": protocol["features"]}
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, directory / "bundle.joblib")
    oof.to_csv(directory / "source_oof.csv", index=False)
    (directory / "selection.json").write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
    return bundle, decision


def evaluate(bundle, frame):
    X, y = model_xy(frame)
    values = {}
    for name in ["reference", "candidate"]:
        model = bundle[name]
        probability = model.predict_proba(X)[:, 1]
        prediction = model.predict(X) if name == "reference" else decision_prediction(
            model, bundle["candidate_key"], bundle["threshold"], bundle["reference_key"], X, probability)
        rows = prediction_rows(frame, probability, prediction)
        values[name] = {"metrics": metrics(y, prediction, probability),
                        "predictions": rows[["record_id", "site", "target", "prediction", "probability", "error_type"]].to_dict("records")}
    return values


def write_report(result, reports):
    rows, predictions = [], []
    for fold in result["nested_folds"]:
        for stage, evaluation in fold["evaluations"].items():
            m = evaluation["metrics"]
            rows.append({"population": "nested_source_site", "site": fold["site"], "stage": stage,
                         **{k: v for k, v in m.items() if k != "confusion_matrix"}, **m["confusion_matrix"]})
            predictions.extend({"population": "nested_source_site", "stage": stage, **p} for p in evaluation["predictions"])
    for stage, evaluation in result["reused_holdout"].items():
        m = evaluation["metrics"]
        rows.append({"population": "reused_holdout", "site": "combined", "stage": stage,
                     **{k: v for k, v in m.items() if k != "confusion_matrix"}, **m["confusion_matrix"]})
        predictions.extend({"population": "reused_holdout", "stage": stage, **p} for p in evaluation["predictions"])
    pd.DataFrame(rows).to_csv(reports / "metrics.csv", index=False)
    frame = pd.DataFrame(predictions)
    frame.to_csv(reports / "predictions.csv", index=False)
    frame[frame.error_type != "correct"].to_csv(reports / "errors.csv", index=False)
    (reports / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["# Targeted source-only error reduction", "",
             "Protocol frozen before new model fitting. The source-only audit informed the search; holdout slices were generated only after the final choice was frozen.", "",
             "## Nested training-center results", "",
             "Macro averages give each of four source centers equal weight. FP/FN sum over 734 outer-validation records. The reference is refitted inside every outer training partition; it is not the already-trained deployed artifact.", "",
             "| Procedure | Balanced accuracy | Accuracy | Recall | Specificity | ROC-AUC | FP | FN |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for stage, summary in result["nested_summary"].items():
        values = " | ".join(f"{summary[k]:.4f}" for k in ["balanced_accuracy", "accuracy", "recall", "specificity", "roc_auc"])
        lines.append(f"| {stage} | {values} | {summary['fp']} | {summary['fn']} |")
    lines += ["", f"Predefined joint success criterion met: **{result['primary_outcome']['all_conditions_met']}**.", "",
              "Success requires higher macro balanced accuracy, recall no lower, specificity loss <=0.02 and accuracy loss <=0.01. Inner safeguards do not guarantee outer improvement.", "",
              "## Frozen final source choice", "", result["final_choice"]["candidate"], "",
              f"Threshold: {result['final_choice']['threshold']:.2f}. No probability recalibration; all 13 predictors retained.", "",
              "## Reused 184-record holdout", "",
              "| Model | Accuracy | Balanced accuracy | Recall | Specificity | ROC-AUC | FP | FN |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for stage, value in result["reused_holdout"].items():
        m = value["metrics"]
        values = " | ".join(f"{m[k]:.4f}" for k in ["accuracy", "balanced_accuracy", "recall", "specificity", "roc_auc"])
        lines.append(f"| {stage} | {values} | {m['confusion_matrix']['fp']} | {m['confusion_matrix']['fn']} |")
    transition = result["holdout_error_transitions"]
    lines += ["", f"Of the active reference's 13 false negatives, {transition['reference_fn_corrected']} were corrected and {transition['reference_tp_became_fn']} previously correct positive cases became false negatives.", "",
              "## Limits and decision", "",
              "No candidate is deployed. Active artifacts, source data, previous reports and external cohort are unchanged. Soft voting combines scores with differing scales and does not establish clinical probability calibration.",
              "Subgroup tables include class denominators; small slices, overlaps and site confounding make causal interpretation inappropriate. No subgroup thresholds, demographic exclusion, row deletion or holdout-driven tuning is used.",
              "The incumbent specification and hypotheses were informed by these historical training data and prior experiments. Nested center estimates are exploratory and conditional on that history. Four centers and reused holdout cannot establish prospective superiority; fold variability is not a confidence interval.",
              "See source_audit_slices.csv for training-only diagnostic patterns, holdout_reference_errors.csv for all 31 active errors, holdout_reference_false_negatives.csv for the 13 FN cases, holdout_reference_slices.csv for descriptive holdout rates, and predictions/errors/metrics CSVs for both procedures.",
              "Saved source_oof.csv files and selection.json contain all inner predictions, memberships, feasibility decisions and threshold scores. Training-only constraints are evaluated against the refitted incumbent at its native decision rule."]
    (reports / "report.md").write_text("\n".join(lines) + "\n")


def run_study(reports=REPORTS, artifacts=ARTIFACTS):
    protocol = load_protocol()
    train, test = source_partitions(protocol)
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    (reports / "frozen_protocol.json").write_bytes(PROTOCOL.read_bytes())
    nested = []
    with TemporaryDirectory(prefix="cardio-targeted-") as cache, threadpool_limits(limits=1):
        templates = candidate_templates(protocol, joblib.Memory(cache, verbose=0))
        for i, (fit, val) in enumerate(make_folds(train, by_site=True), 1):
            a, b = train.iloc[fit], train.iloc[val]
            assert_disjoint(a, b)
            print(f"Outer fold {i}/4: {b.site.iloc[0]}", flush=True)
            directory = artifacts / f"outer_{i}"
            bundle, decision = fit_and_freeze(a, protocol, templates, directory)
            sha = digest(directory / "selection.json")
            evaluations = evaluate(bundle, b)
            assert digest(directory / "selection.json") == sha
            nested.append({"site": str(b.site.iloc[0]), "training_ids": a.index.tolist(), "validation_ids": b.index.tolist(),
                           "choice": decision["selected"], "selection_sha256": sha, "evaluations": evaluations})
        print("Final training-only selection", flush=True)
        bundle, decision = fit_and_freeze(train, protocol, templates, artifacts / "final")
        sha = digest(artifacts / "final/selection.json")
        # First holdout access for this experiment's scores/error slices follows the frozen decision.
        holdout = evaluate(bundle, test)
        deployed = joblib.load(settings.MODEL_PATH)
        X, y = model_xy(test)
        p, native = deployed.predict_proba(X)[:, 1], deployed.predict(X)
        np.testing.assert_allclose(p, [r["probability"] for r in holdout["reference"]["predictions"]], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(native, [r["prediction"] for r in holdout["reference"]["predictions"]])
        audit = prediction_rows(test, p, native)
        audit[audit.error_type != "correct"].to_csv(reports / "holdout_reference_errors.csv", index=False)
        audit[audit.error_type == "FN"].to_csv(reports / "holdout_reference_false_negatives.csv", index=False)
        pd.DataFrame(error_slices(audit)).to_csv(reports / "holdout_reference_slices.csv", index=False)
        candidate_pred = np.array([row["prediction"] for row in holdout["candidate"]["predictions"]])
        transition = {"reference_fn_corrected": int(np.sum((y == 1) & (native == 0) & (candidate_pred == 1))),
                      "reference_tp_became_fn": int(np.sum((y == 1) & (native == 1) & (candidate_pred == 0))),
                      "reference_fp_corrected": int(np.sum((y == 0) & (native == 1) & (candidate_pred == 0))),
                      "reference_tn_became_fp": int(np.sum((y == 0) & (native == 0) & (candidate_pred == 1)))}
        assert digest(artifacts / "final/selection.json") == sha
    summary = {}
    for stage in ["reference", "candidate"]:
        values = [fold["evaluations"][stage]["metrics"] for fold in nested]
        summary[stage] = {key: float(np.mean([v[key] for v in values])) for key in values[0] if key != "confusion_matrix"}
        summary[stage].update({key: sum(v["confusion_matrix"][key] for v in values) for key in ["tn", "fp", "fn", "tp"]})
    deltas = {key: summary["candidate"][key] - summary["reference"][key] for key in ["balanced_accuracy", "recall", "specificity", "accuracy", "roc_auc"]}
    success = deltas["balanced_accuracy"] > 1e-12 and deltas["recall"] >= -1e-12 and deltas["specificity"] >= -.02 - 1e-12 and deltas["accuracy"] >= -.01 - 1e-12
    result = {"protocol": protocol, "nested_folds": nested, "nested_summary": summary,
              "final_choice": decision["selected"], "training_ids": train.index.tolist(), "holdout_ids": test.index.tolist(),
              "reused_holdout": holdout, "holdout_error_transitions": transition,
              "primary_outcome": {"deltas": deltas, "all_conditions_met": bool(success), "promotion": "none_research_only"},
              "provenance": {"protocol_sha256": digest(PROTOCOL), "final_selection_sha256": sha,
                             "active_model_sha256": digest(settings.MODEL_PATH),
                             "source_hashes": {str(path.relative_to(ROOT)): digest(path) for path in [Path(__file__), ROOT / "src/models/error_audit.py", ROOT / "src/models/missingness_study.py", ROOT / "src/models/selection.py", ROOT / "src/models/decision.py", ROOT / "src/data/preprocessing.py", ROOT / "src/data/multicenter.py"]}}}
    write_report(result, reports)
    print(json.dumps(result["primary_outcome"], indent=2), flush=True)
    print(f"Saved targeted study: {reports}", flush=True)
    return result


if __name__ == "__main__":
    run_study()
