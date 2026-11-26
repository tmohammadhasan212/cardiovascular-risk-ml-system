"""Native-NaN boosting, nested source-site assessment and bounded stopping review."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from src.config import settings
from src.data.multicenter import model_xy
from src.models.error_audit import incumbent_template
from src.models.missingness_study import ROOT, digest, source_partitions
from src.models.selection import make_folds
from src.models.targeted_study import evaluate, select_pair, site_scores

PROTOCOL = ROOT / "experiments/native_missingness_v1.json"
REPORTS = ROOT / "data/reports/native_missingness_v1"
ARTIFACTS = ROOT / "models/native_missingness_v1"


class EmptyTrainingColumnGuard(TransformerMixin, BaseEstimator):
    """Constant fallback only for columns with no observed training values.

    sklearn 1.9.1 binning fails on an all-NaN column. Its held-out values must
    never determine a replacement. Partially missing columns retain native NaN.
    """

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        if values.ndim != 2:
            raise ValueError("Expected a feature matrix")
        self.n_features_in_ = values.shape[1]
        self.empty_ = np.isnan(values).all(axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self, "empty_")
        values = np.array(X, dtype=float, copy=True)
        if values.ndim != 2 or values.shape[1] != self.n_features_in_:
            raise ValueError("Feature width changed")
        values[:, self.empty_] = 0.
        return values


def load_protocol():
    protocol = json.loads(PROTOCOL.read_text())
    for key in ["source_cohort", "source_partition_report", "active_model"]:
        path_key = "active_model_path" if key == "active_model" else key
        if digest(ROOT / protocol[path_key]) != protocol[key + "_sha256"]:
            raise ValueError(f"Frozen input changed: {key}")
    if protocol["features"] != settings.ALL_FEATURE_COLUMNS:
        raise ValueError("Native study requires the frozen 13-feature input contract")
    return protocol


def native_pipeline(config, seed=42):
    numeric, categorical = settings.NUMERICAL_FEATURES, settings.CATEGORICAL_FEATURES
    processor = ColumnTransformer([
        ("num", "passthrough", numeric),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                               encoded_missing_value=np.nan), categorical)], remainder="drop")
    classifier = HistGradientBoostingClassifier(
        **{key: value for key, value in config.items() if key != "key"},
        categorical_features=[False] * len(numeric) + [True] * len(categorical),
        early_stopping=False, random_state=seed)
    return Pipeline([("preprocessor", processor), ("empty_guard", EmptyTrainingColumnGuard()), ("classifier", classifier)])


def candidate_templates(protocol):
    templates = {protocol["reference_key"]: incumbent_template()}
    templates.update({c["key"]: native_pipeline(c, protocol["seed"]) for c in protocol["native_candidates"]})
    if len(templates) != len(protocol["native_candidates"]) + 1:
        raise ValueError("Duplicate frozen candidate keys")
    return templates


def feasibility(deltas, constraints):
    return all(deltas[metric] >= constraints[name] - 1e-12 for metric, name in [
        ("recall", "minimum_macro_recall_delta"), ("specificity", "minimum_macro_specificity_delta"),
        ("accuracy", "minimum_macro_accuracy_delta")])


def select_source(train, protocol, templates):
    X, y = model_xy(train)
    folds = make_folds(train, by_site=True)
    oof, native = {}, np.empty(len(train), dtype=int)
    for key, template in templates.items():
        probability = np.empty(len(train))
        for fit, val in folds:
            pipeline = clone(template).fit(X.iloc[fit], y.iloc[fit])
            probability[val] = pipeline.predict_proba(X.iloc[val])[:, 1]
            if key == protocol["reference_key"]:
                native[val] = pipeline.predict(X.iloc[val])
        oof[key] = probability
    reference = site_scores(y, native, oof[protocol["reference_key"]], train.site)
    scan = []
    for key, probability in oof.items():
        for threshold in protocol["thresholds"]:
            prediction = native if key == protocol["reference_key"] and threshold == .5 else probability >= threshold
            scores = site_scores(y, prediction, probability, train.site)
            deltas = {metric: scores["macro"][metric] - reference["macro"][metric] for metric in reference["macro"]}
            scan.append({"candidate": key, "threshold": threshold, "scores": scores,
                         "deltas_vs_reference": deltas, "feasible": bool(feasibility(deltas, protocol["selection_constraints"]))})
    selected = select_pair(scan, protocol["reference_key"])
    decision = {"protocol_sha256": digest(PROTOCOL), "training_ids": train.index.tolist(),
                "folds": [{"fit_ids": train.iloc[a].index.tolist(), "validation_ids": train.iloc[b].index.tolist()} for a, b in folds],
                "reference_oof_scores": reference, "selected": selected, "scan": scan}
    scores = pd.DataFrame({"record_id": train.index, "site": train.site.to_numpy(), "target": y.to_numpy(),
                           "reference_native_prediction": native, **oof})
    return decision, scores


def fit_source(train, protocol, templates, directory):
    decision, scores = select_source(train, protocol, templates)
    X, y = model_xy(train)
    chosen = decision["selected"]
    bundle = {"candidate": clone(templates[chosen["candidate"]]).fit(X, y),
              "reference": clone(templates[protocol["reference_key"]]).fit(X, y),
              "candidate_key": chosen["candidate"], "reference_key": protocol["reference_key"],
              "threshold": chosen["threshold"], "input_feature_columns": protocol["features"]}
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, directory / "bundle.joblib")
    scores.to_csv(directory / "source_oof.csv", index=False)
    (directory / "selection.json").write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
    print(f"  frozen {chosen['candidate']} @ {chosen['threshold']:.2f}", flush=True)
    return bundle, decision


def summarize(folds):
    summary = {}
    for stage in ["reference", "candidate"]:
        values = [fold["evaluations"][stage]["metrics"] for fold in folds]
        summary[stage] = {key: float(np.mean([v[key] for v in values])) for key in values[0] if key != "confusion_matrix"}
        summary[stage].update({key: sum(v["confusion_matrix"][key] for v in values) for key in ["tn", "fp", "fn", "tp"]})
    return summary


def primary_outcome(summary, protocol):
    deltas = {key: summary["candidate"][key] - summary["reference"][key] for key in ["balanced_accuracy", "recall", "specificity", "accuracy", "roc_auc"]}
    gate = protocol["primary_gate"]
    passed = (deltas["balanced_accuracy"] >= gate["minimum_macro_balanced_accuracy_gain"] - 1e-12
              and feasibility(deltas, gate))
    return {"deltas": deltas, "gate_passed": bool(passed),
            "next_action": "fresh_validation_of_research_candidate" if passed else "pause_same_data_tuning_prioritize_data_and_fresh_validation",
            "accuracy_ceiling_proven": False, "deployment": "none"}


def source_subset(frame, fraction, seed):
    if not 0 < fraction <= 1:
        raise ValueError("Fraction must be in (0,1]")
    if fraction == 1:
        return frame.copy()
    rng, selected = np.random.default_rng(seed), set()
    for _, group in frame.groupby(["site", "target"], sort=True):
        count = min(len(group), max(2, int(np.ceil(fraction * len(group)))))
        selected.update(rng.choice(group.index.to_numpy(), size=count, replace=False))
    return frame.loc[frame.index.isin(selected)].copy()


def learning_curves(train, protocol):
    config = {"learning_rate": .05, "max_leaf_nodes": 7, "min_samples_leaf": 20,
              "l2_regularization": 10., "class_weight": None, "max_iter": 200}
    models = {"fixed_incumbent": incumbent_template(), "fixed_native_hgb": native_pipeline(config)}
    records, membership = [], []
    for fit, val in make_folds(train, by_site=True):
        available, validation = train.iloc[fit], train.iloc[val]
        for fraction in protocol["learning_curve"]["fractions"]:
            seeds = [protocol["learning_curve"]["full_fraction_seed_only"]] if fraction == 1 else protocol["learning_curve"]["subset_seeds"]
            for seed in seeds:
                subset = source_subset(available, fraction, seed)
                X, y = model_xy(subset)
                X_val, y_val = model_xy(validation)
                membership.append({"site": str(validation.site.iloc[0]), "fraction": fraction, "seed": seed,
                                   "fit_ids": subset.index.tolist(), "validation_ids": validation.index.tolist()})
                for key, template in models.items():
                    fitted = clone(template).fit(X, y)
                    p, v = fitted.predict_proba(X)[:, 1], fitted.predict_proba(X_val)[:, 1]
                    score = site_scores(y, fitted.predict(X), p, subset.site)["macro"]
                    evaluated = site_scores(y_val, fitted.predict(X_val), v, validation.site)["macro"]
                    records.append({"model": key, "site": str(validation.site.iloc[0]), "fraction": fraction,
                                    "seed": seed, "training_records": len(subset),
                                    **{f"train_{k}": value for k, value in score.items()},
                                    **{f"validation_{k}": value for k, value in evaluated.items()}})
        print(f"  learning curves: excluded {validation.site.iloc[0]}", flush=True)
    frame = pd.DataFrame(records)
    columns = [c for c in frame if c.startswith("train_") or c.startswith("validation_")] + ["training_records"]
    center_mean = frame.groupby(["model", "fraction", "site"], as_index=False)[columns].mean()
    macro = center_mean.groupby(["model", "fraction"], as_index=False)[columns].mean()
    return frame, macro, membership


def write_reports(result, reports):
    rows, predictions = [], []
    for fold in result["nested_folds"]:
        for stage, value in fold["evaluations"].items():
            metric = value["metrics"]
            rows.append({"population": "nested_source_site", "site": fold["site"], "stage": stage,
                         **{k: v for k, v in metric.items() if k != "confusion_matrix"}, **metric["confusion_matrix"]})
            predictions.extend({"population": "nested_source_site", "stage": stage, **p} for p in value["predictions"])
    if result["reused_holdout"] is not None:
        for stage, value in result["reused_holdout"].items():
            metric = value["metrics"]
            rows.append({"population": "reused_holdout", "site": "combined", "stage": stage,
                         **{k: v for k, v in metric.items() if k != "confusion_matrix"}, **metric["confusion_matrix"]})
            predictions.extend({"population": "reused_holdout", "stage": stage, **p} for p in value["predictions"])
    pd.DataFrame(rows).to_csv(reports / "metrics.csv", index=False)
    frame = pd.DataFrame(predictions)
    frame.to_csv(reports / "predictions.csv", index=False)
    frame[frame.error_type != "correct"].to_csv(reports / "errors.csv", index=False)
    (reports / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["# Native missingness and stopping review", "",
             "32 native-missingness boosting configurations plus the exact incumbent, 21 thresholds each. All choices repeat within source-training centers. Historical adaptive research, not prospective independent validation.", "",
             "## Nested source-center means", "",
             "| Procedure | Balanced accuracy | Accuracy | Recall | Specificity | AUC | FP | FN |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for stage, row in result["nested_summary"].items():
        values = " | ".join(f"{row[k]:.4f}" for k in ["balanced_accuracy", "accuracy", "recall", "specificity", "roc_auc"])
        lines.append(f"| {stage} | {values} | {row['fp']} | {row['fn']} |")
    lines += ["", "All non-count columns are equal-center means; FP/FN sum over 734 outer-validation rows.", "",
              f"Predefined improvement gate passed: **{result['primary_outcome']['gate_passed']}**.", "",
              "The gate requires at least +0.01 macro balanced accuracy, no recall loss, specificity loss <=0.02, and accuracy loss <=0.01. These are research criteria, not clinical acceptance limits.", "",
              f"Next action: **{result['primary_outcome']['next_action']}**.", "",
              f"Reused holdout scored: **{result['holdout_scored']}**. A failed gate skips further scoring of the 184 reused records.", "",
              "## Frozen final research choice", "", f"{result['final_choice']['candidate']} @ {result['final_choice']['threshold']:.2f}", "",
              "## Source-only learning curves", "",
              "Fixed incumbent and fixed regularized native HGB; no curve-driven retuning. Sample 35%, 65%, 100% of each remaining training site's target strata. At smaller sizes average three subset seeds within center, then average four centers equally. Full-size fits run once per center.", "",
              "| Fixed model | Fraction | Mean training rows | Train balanced accuracy | Excluded-center balanced accuracy | Excluded-center AUC |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in result["learning_curve_summary"]:
        lines.append(f"| {row['model']} | {row['fraction']:.2f} | {row['training_records']:.1f} | {row['train_balanced_accuracy']:.4f} | {row['validation_balanced_accuracy']:.4f} | {row['validation_roc_auc']:.4f} |")
    lines += ["", "## Interpretation", "",
              "A failed gate after the two prior negative studies supports pausing unbounded tuning on this dataset. It does not prove the model has reached an accuracy ceiling or that all algorithms would fail. Learning curves are diagnostic, conditional on four historical centers; they cannot prove how future independent data will perform.",
              "Prioritize compatible new data, improved measurement completeness, a well-defined diagnostic target and a genuinely fresh representative validation set. The separate 303-record external cohort cannot supply the absent 13-feature validation contract.",
              "Native category encoders fit only on training rows; missing and unseen categories remain missing for the classifier except columns wholly empty in training, which receive a constant zero fallback at both fit and prediction to avoid a library binning failure. Partially missing features are not imputed. No row deletion, site input, demographic thresholds, or future-risk claim is introduced. Early stopping is disabled; no outer center is used as an early-stopping set.",
              "No deployment change. Source data, previous reports, active model and external cohort are preserved."]
    if result["reused_holdout"] is not None:
        lines += ["", "## Gated reused holdout (descriptive only)", "", "| Stage | Accuracy | FP | FN |", "| --- | ---: | ---: | ---: |"]
        for key, value in result["reused_holdout"].items():
            m = value["metrics"]
            lines.append(f"| {key} | {m['accuracy']:.4f} | {m['confusion_matrix']['fp']} | {m['confusion_matrix']['fn']} |")
    (reports / "report.md").write_text("\n".join(lines) + "\n")


def run_study(reports=REPORTS, artifacts=ARTIFACTS):
    protocol = load_protocol()
    train, test = source_partitions(protocol)
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    (reports / "frozen_protocol.json").write_bytes(PROTOCOL.read_bytes())
    nested = []
    with threadpool_limits(limits=1):
        templates = candidate_templates(protocol)
        for i, (fit, val) in enumerate(make_folds(train, by_site=True), 1):
            source, validation = train.iloc[fit], train.iloc[val]
            print(f"Outer fold {i}/4: {validation.site.iloc[0]}", flush=True)
            bundle, decision = fit_source(source, protocol, templates, artifacts / f"outer_{i}")
            sha = digest(artifacts / f"outer_{i}/selection.json")
            evaluation = evaluate(bundle, validation)
            assert sha == digest(artifacts / f"outer_{i}/selection.json")
            nested.append({"site": str(validation.site.iloc[0]), "training_ids": source.index.tolist(),
                           "validation_ids": validation.index.tolist(), "choice": decision["selected"],
                           "selection_sha256": sha, "evaluations": evaluation})
        summary = summarize(nested)
        outcome = primary_outcome(summary, protocol)
        print(f"Nested gate passed: {outcome['gate_passed']}", flush=True)
        curve, curve_summary, memberships = learning_curves(train, protocol)
        curve.to_csv(reports / "learning_curve.csv", index=False)
        curve_summary.to_csv(reports / "learning_curve_summary.csv", index=False)
        (reports / "learning_curve_memberships.json").write_text(json.dumps(memberships, indent=2) + "\n")
        print("Final source-only selection", flush=True)
        bundle, decision = fit_source(train, protocol, templates, artifacts / "final")
        sha = digest(artifacts / "final/selection.json")
        holdout = evaluate(bundle, test) if outcome["gate_passed"] else None
        assert sha == digest(artifacts / "final/selection.json")
    source_files = [Path(__file__), ROOT / "src/models/targeted_study.py", ROOT / "src/models/error_audit.py",
                    ROOT / "src/models/missingness_study.py", ROOT / "src/models/selection.py", ROOT / "src/data/multicenter.py", ROOT / "src/data/preprocessing.py"]
    result = {"protocol": protocol, "training_ids": train.index.tolist(), "holdout_ids": test.index.tolist(),
              "nested_folds": nested, "nested_summary": summary, "primary_outcome": outcome,
              "final_choice": decision["selected"], "holdout_scored": bool(outcome["gate_passed"]), "reused_holdout": holdout,
              "learning_curve_summary": curve_summary.to_dict("records"),
              "provenance": {"protocol_sha256": digest(PROTOCOL), "final_selection_sha256": sha,
                             "source_hashes": {str(path.relative_to(ROOT)): digest(path) for path in source_files}}}
    write_reports(result, reports)
    print(json.dumps(outcome, indent=2), flush=True)
    return result


if __name__ == "__main__":
    run_study()
