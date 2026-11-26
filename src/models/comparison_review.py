"""Paired fixed-grid family comparison reconstructed from frozen inner choices."""

from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.config import settings
from src.data.multicenter import model_xy
from src.data.preprocessing import build_preprocessor
from src.models.evaluation_integrity import recorded_folds, validate_cv
from src.models.evaluation_review import METRICS, evaluate_pipeline, seeded_specs
from src.models.missingness_study import ROOT, digest, source_partitions
from src.models.selection import assert_disjoint, rank_candidates
from src.models.validate_targeted_study import check_close

PROTOCOL = ROOT / "experiments/model_comparison_review_v1.json"
REPORTS = ROOT / "data/reports/model_comparison_review_v1"
ARTIFACTS = ROOT / "models/model_comparison_review_v1"
DUMMY = "Dummy prior"


def load_protocol():
    protocol = json.loads(PROTOCOL.read_text())
    for key in ["source_cohort", "source_partition_report", "parent_results"]:
        if digest(ROOT / protocol[key]) != protocol[key + "_sha256"]:
            raise ValueError(f"Frozen comparison input changed: {key}")
    if digest(settings.MODEL_PATH) != protocol["active_model_sha256"]:
        raise ValueError("Active release changed")
    for path, expected in protocol["parent_selections_sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Parent training decision changed: {path}")
    if protocol["features"] != settings.ALL_FEATURE_COLUMNS:
        raise ValueError("Comparison input contract changed")
    actual = {k: value[0].named_steps["classifier"].get_params(deep=False) for k, value in seeded_specs(protocol, 42).items()}
    if actual != protocol["parent_seeded_classifier_parameters_at_42"]:
        raise ValueError("Classifier defaults differ from the frozen manifest")
    return protocol


def audit_inner_choices(source, decision, protocol, *, by_site=False):
    if decision["training_ids"] != source.index.tolist():
        raise ValueError("Refit population differs from frozen training population")
    selection = decision["selection"]
    inner = recorded_folds(source, selection["folds"])
    validate_cv(source, inner, by_site=by_site)
    if len(inner) != protocol["expected_inner_folds"]:
        raise ValueError("Unexpected inner-fold budget")
    comparison = selection["model_comparison"]
    if set(comparison) != set(protocol["model_grids"]) or len(comparison) != protocol["expected_families"]:
        raise ValueError("Every declared family must be tuned")
    if rank_candidates(comparison)[0] != selection["selected_model"]:
        raise ValueError("Family selection disagrees with training CV")
    fingerprint = sha256(json.dumps(selection["folds"], sort_keys=True).encode()).hexdigest()
    rows = []
    for family, row in sorted(comparison.items()):
        grid = list(ParameterGrid(protocol["model_grids"][family]))
        encoded = [json.dumps(c, sort_keys=True) for c in grid]
        if len(grid) != protocol["expected_configurations_per_family"] or len(set(encoded)) != len(grid):
            raise ValueError("Search budget must contain four unique configurations per family")
        actual = row["configurations"]
        if [c["params"] for c in actual] != grid:
            raise ValueError("Recorded search differs from the frozen ordered grid")
        means = []
        for config in actual:
            aucs = np.asarray(config["fold_roc_auc"], dtype=float)
            if len(aucs) != len(inner) or not np.isfinite(aucs).all() or ((aucs < 0) | (aucs > 1)).any():
                raise ValueError("Invalid recorded inner AUCs")
            mean = float(np.mean(aucs))
            if abs(mean - config["mean_roc_auc"]) > 1e-12:
                raise ValueError("Recorded CV mean is inconsistent")
            means.append(mean)
        # GridSearchCV selects the first exact highest scoring grid entry.
        best = int(np.argmax([c["mean_roc_auc"] for c in actual]))
        if actual[best]["params"] != row["best_params"] or abs(row["cv_roc_auc_mean"] - means[best]) > 1e-12:
            raise ValueError("Best parameters disagree with recorded inner CV")
        if len(protocol["model_grids"][family]) != 1:
            raise ValueError("Endpoint diagnostic requires the declared one-parameter grids")
        parameter = next(iter(protocol["model_grids"][family]))
        rows.append({"family": family, "varied_parameter": parameter,
                     "grid_values_json": json.dumps(protocol["model_grids"][family][parameter]),
                     "selected_value_json": json.dumps(row["best_params"][parameter]),
                     "selected_grid_position": best, "first_listed_value": best == 0,
                     "last_listed_value": best == len(grid) - 1, "endpoint_hit": best in [0, len(grid) - 1],
                     "near_best_ties_1e12": sum(abs(v - means[best]) <= 1e-12 for v in means),
                     "configurations": len(grid), "inner_folds": len(inner),
                     "recorded_external_cv_fits": len(grid) * len(inner), "recorded_search_refits": 1,
                     "inner_membership_sha256": fingerprint, "best_inner_auc": means[best]})
    return rows


def preprocessing_fingerprint(pipeline, X):
    processor = pipeline.named_steps["preprocessor"]
    matrix = np.ascontiguousarray(processor.transform(X), dtype="<f8")
    if not np.isfinite(matrix).all():
        raise ValueError("Preprocessing produced non-finite model inputs")
    return {"feature_names": list(processor.get_feature_names_out()), "shape": list(matrix.shape),
            "transformed_training_sha256": sha256(matrix.tobytes()).hexdigest()}


def reconstruct_source(source, decision, protocol, estimator_seed, *, by_site=False):
    """No outer evaluation frame or scores are accepted by parameter reconstruction."""
    audit = audit_inner_choices(source, decision, protocol, by_site=by_site)
    specs = seeded_specs(protocol, estimator_seed)
    X, y = model_xy(source)
    fitted, diagnostics, reference = {}, [], None
    for family in sorted(protocol["model_grids"]):
        pipeline = clone(specs[family][0]).set_params(**decision["selection"]["model_comparison"][family]["best_params"])
        start = perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline.fit(X, y)
        seconds = perf_counter() - start
        fingerprint = preprocessing_fingerprint(pipeline, X)
        if reference is None:
            reference = fingerprint
        if fingerprint != reference:
            raise ValueError("Family preprocessing or feature exposure differs")
        fitted[family] = pipeline
        diagnostics.append({"family": family, "reconstruction_refits": 1, "refit_seconds": seconds,
                            "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
                            "classifier_parameters": pipeline.named_steps["classifier"].get_params(deep=False),
                            "preprocessing": fingerprint})
    dummy = Pipeline([("preprocessor", build_preprocessor()), ("classifier", DummyClassifier(strategy="prior"))])
    start = perf_counter()
    dummy.fit(X, y)
    elapsed = perf_counter() - start
    fingerprint = preprocessing_fingerprint(dummy, X)
    if fingerprint != reference:
        raise ValueError("Dummy preprocessing differs from family preprocessing")
    fitted[DUMMY] = dummy
    diagnostics.append({"family": DUMMY, "reconstruction_refits": 1, "refit_seconds": elapsed, "warnings": [],
                        "classifier_parameters": dummy.named_steps["classifier"].get_params(deep=False), "preprocessing": fingerprint})
    return fitted, audit, diagnostics


def run_partition(source, validation, parent_fold, decision, protocol, directory):
    assert_disjoint(source, validation)
    if parent_fold["training_ids"] != source.index.tolist() or parent_fold["validation_ids"] != validation.index.tolist():
        raise ValueError("Outer membership differs from frozen parent")
    fitted, audit, diagnostics = reconstruct_source(source, decision, protocol, parent_fold["estimator_seed"],
                                                   by_site=parent_fold["scheme"] == "held_out_site")
    directory.mkdir(parents=True, exist_ok=True)
    frozen = {"protocol_sha256": digest(PROTOCOL), "training_ids": source.index.tolist(),
              "parent_selection_sha256": parent_fold["selection_sha256"],
              "selected_by_training_cv": decision["selection"]["selected_model"],
              "best_params": {key: row["best_params"] for key, row in decision["selection"]["model_comparison"].items()},
              "audit": audit, "diagnostics": diagnostics}
    (directory / "comparison.json").write_text(json.dumps(frozen, indent=2, allow_nan=False) + "\n")
    joblib.dump(fitted, directory / "all_families.joblib")
    decision_hash, models_hash = digest(directory / "comparison.json"), digest(directory / "all_families.joblib")
    evaluations = {}
    prediction_costs = {}
    X_val, _ = model_xy(validation)
    for family, pipeline in fitted.items():
        evaluations[family] = evaluate_pipeline(pipeline, validation)
        # Diagnostic warm second pass only, not a controlled latency benchmark.
        start = perf_counter()
        pipeline.predict_proba(X_val)
        pipeline.predict(X_val)
        prediction_costs[family] = perf_counter() - start
    # Controls are comparisons only; parameters have already been fixed and saved.
    selected = frozen["selected_by_training_cv"]
    check_close(evaluations[selected], parent_fold["evaluations"]["selected"])
    check_close(evaluations[DUMMY], parent_fold["evaluations"]["dummy"])
    assert decision_hash == digest(directory / "comparison.json") and models_hash == digest(directory / "all_families.joblib")
    (directory / "prediction_costs.json").write_text(json.dumps(prediction_costs, indent=2) + "\n")
    return evaluations, frozen, decision_hash, models_hash


def summarize(folds):
    repeat_rows, summary, pairs = [], [], []
    for scheme, seed in sorted({(f["scheme"], f["repeat_seed"]) for f in folds}):
        group = [f for f in folds if f["scheme"] == scheme and f["repeat_seed"] == seed]
        for family in sorted(group[0]["metrics"]):
            values = [f["metrics"][family] for f in group]
            repeat_rows.append({"scheme": scheme, "repeat_seed": seed, "family": family, "outer_folds": len(group),
                                **{k: float(np.mean([m[k] for m in values])) for k in METRICS},
                                **{k: sum(m["confusion_matrix"][k] for m in values) for k in ["tn", "fp", "fn", "tp"]}})
    for scheme, family in sorted({(r["scheme"], r["family"]) for r in repeat_rows}):
        group = [r for r in repeat_rows if r["scheme"] == scheme and r["family"] == family]
        for metric in METRICS:
            values = [r[metric] for r in group]
            summary.append({"scheme": scheme, "family": family, "metric": metric, "repeats": len(group),
                            "mean": float(np.mean(values)), "sd": float(np.std(values)), "min": float(min(values)), "max": float(max(values))})
    for fold in folds:
        reference = fold["metrics"][fold["selected_by_training_cv"]]
        for family, m in fold["metrics"].items():
            if family != DUMMY:
                pairs.append({"scheme": fold["scheme"], "repeat_seed": fold["repeat_seed"], "outer_fold": fold["outer_fold"],
                              "family": family, "reference_family": fold["selected_by_training_cv"],
                              **{f"delta_{k}": m[k] - reference[k] for k in METRICS}})
    return repeat_rows, summary, pairs


def write_reports(result, predictions, audit, diagnostics, reports):
    repeat_rows, summary, pairs = summarize(result["folds"])
    result.update(repeat_summary=repeat_rows, family_summary=summary)
    pd.DataFrame(repeat_rows).to_csv(reports / "repeat_metrics.csv", index=False)
    pd.DataFrame(summary).to_csv(reports / "family_summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(reports / "paired_deltas.csv", index=False)
    frame = pd.DataFrame(predictions)
    frame.to_csv(reports / "predictions.csv", index=False)
    frame[frame.error_type != "correct"].to_csv(reports / "errors.csv", index=False)
    pd.DataFrame(audit).to_csv(reports / "search_audit.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(reports / "refit_costs.csv", index=False)
    flat = [{"scheme": f["scheme"], "repeat_seed": f["repeat_seed"], "outer_fold": f["outer_fold"], "family": family,
             **{k: v for k, v in m.items() if k != "confusion_matrix"}, **m["confusion_matrix"]}
            for f in result["folds"] for family, m in f["metrics"].items()]
    pd.DataFrame(flat).to_csv(reports / "outer_metrics.csv", index=False)
    a = pd.DataFrame(audit)
    endpoints = a.groupby(["scheme", "family"], as_index=False).agg(partitions=("endpoint_hit", "size"), endpoint_hits=("endpoint_hit", "sum"),
                                                                 first_value_hits=("first_listed_value", "sum"), last_value_hits=("last_listed_value", "sum"))
    endpoints.to_csv(reports / "grid_endpoints.csv", index=False)
    (reports / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["# Weakness 3: controlled model-comparison review", "",
             "Reconstruct all seven families from their frozen inner-CV choices on the same 27 source-only outer partitions. No new tuning, grid expansion, threshold search, best-seed choice or deployment change.", "",
             "## Budget and exposure audit", "",
             "Every family: four unique ordered configurations, three shared inner folds (12 visible CV fits), one recorded search refit, and one reconstruction refit. All eight fitted pipelines, including dummy, have identical transformed training matrices and feature names within each outer partition.",
             "This equal visible budget does not establish equal CPU time, internal solver work, optimization adequacy or best achievable family performance. Timing logs describe reconstruction only; SVC probability fitting has internal CV. Many important parameters remain fixed."]
    for scheme in sorted({s["scheme"] for s in summary}):
        lines += ["", f"## {scheme}: descriptive mean outer metrics", "",
                  "| Family | AUC | Balanced accuracy | Accuracy | Recall | Specificity |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        families = sorted({s["family"] for s in summary if s["scheme"] == scheme} - {DUMMY}) + [DUMMY]
        for family in families:
            values = [next(r["mean"] for r in summary if r["scheme"] == scheme and r["family"] == family and r["metric"] == k)
                      for k in ["roc_auc", "balanced_accuracy", "accuracy", "recall", "specificity"]]
            lines.append(f"| {family} | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    lines += ["", "## Ordered-grid endpoint diagnostics", "",
              "Counts below use the inherited inner-CV selections, not outer-score ranking. An endpoint hit is not proof that performance would improve outside the grid; None denotes unlimited depth, not a numeric upper bound.", "",
              "| Family | Partitions | First/last listed value selected |", "| --- | ---: | ---: |"]
    for family, group in a.groupby("family", sort=True):
        lines.append(f"| {family} | {len(group)} | {int(group.endpoint_hit.sum())} |")
    lines += ["", "## Completion and limits", "",
              "The procedural gap is addressed for this explicitly limited fixed-grid benchmark: every family is tuned, compared on paired outer data, fully specified, and reported with the same measured inputs and baseline. Equal optimization difficulty and global algorithm superiority are not claimed.",
              "Reported family rows are alphabetical. Paired deltas to the training-selected family are descriptive, not significance tests. Do not choose a new deployment winner from these previously exposed outer scores. The active release and earlier artifacts are preserved.",
              "The 184 reused holdout and source-distinct external cohort are not scored. All 734 source records and their outer partitions were previously inspected in the parent evaluation review, so these are reconstructed historical research comparisons, not fresh validation.",
              "Repeats and folds are dependent; SD/range are not confidence intervals. Site and stratified schemes represent different populations/training sizes and stay separate. Raw probability losses do not establish clinical calibration. Native SVC class decisions may differ from probability >=0.5.",
              "See search_audit.csv, grid_endpoints.csv, refit_costs.csv, outer/repeat/family metrics, paired deltas, all prediction/error records, and validation.json. Reconstruction timing does not reconstruct historical GridSearchCV fit times. Prediction timing is one warm second pass of predict_proba plus predict including preprocessing; it is not a controlled latency benchmark."]
    (reports / "report.md").write_text("\n".join(lines) + "\n")


def run_review(reports=REPORTS, artifacts=ARTIFACTS):
    protocol = load_protocol()
    train, holdout = source_partitions(protocol)
    parent = json.loads((ROOT / protocol["parent_results"]).read_text())
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    (reports / "frozen_protocol.json").write_bytes(PROTOCOL.read_bytes())
    folds, predictions, audit_rows, costs = [], [], [], []
    with threadpool_limits(limits=1):
        for f in parent["folds"]:
            metadata = {k: f[k] for k in ["scheme", "repeat_seed", "estimator_seed", "outer_fold"]}
            source, validation = train.loc[f["training_ids"]], train.loc[f["validation_ids"]]
            if (set(source.index) | set(validation.index)) & set(holdout.index):
                raise ValueError("Excluded combined holdout entered reconstruction")
            parent_dir = ROOT / "models/evaluation_review_v1" / f["scheme"] / f"seed_{f['repeat_seed']}" / f"fold_{f['outer_fold']}"
            decision = json.loads((parent_dir / "selection.json").read_text())
            directory = artifacts / f["scheme"] / f"seed_{f['repeat_seed']}" / f"fold_{f['outer_fold']}"
            values, frozen, sha, bundle_sha = run_partition(source, validation, f, decision, protocol, directory)
            folds.append({**metadata, "training_ids": source.index.tolist(), "validation_ids": validation.index.tolist(),
                          "selected_by_training_cv": frozen["selected_by_training_cv"], "comparison_sha256": sha, "bundle_sha256": bundle_sha,
                          "prediction_timing_sha256": digest(directory / "prediction_costs.json"),
                          "metrics": {family: value["metrics"] for family, value in values.items()}})
            predictions.extend({**metadata, "family": family, **p} for family, value in values.items() for p in value["predictions"])
            audit_rows.extend({**metadata, **row} for row in frozen["audit"])
            prediction_costs = json.loads((directory / "prediction_costs.json").read_text())
            costs.extend({**metadata, "family": row["family"], "refit_seconds": row["refit_seconds"],
                          "predict_seconds": prediction_costs[row["family"]], "reconstruction_refits": 1,
                          "warning_count": len(row["warnings"])} for row in frozen["diagnostics"])
            print(f"{f['scheme']} seed {f['repeat_seed']} fold {f['outer_fold']}: seven families + dummy; controls reproduced", flush=True)
    source_files = [Path(__file__), ROOT / "src/models/evaluation_review.py", ROOT / "src/models/evaluation_integrity.py",
                    ROOT / "src/models/selection.py", ROOT / "src/models/train.py", ROOT / "src/data/preprocessing.py", ROOT / "src/models/evaluate.py"]
    result = {"protocol": protocol, "training_ids": train.index.tolist(), "excluded_holdout_ids": holdout.index.tolist(), "folds": folds,
              "holdout_scored": False, "external_scored": False, "deployment_changed": False,
              "completion": {"controlled_fixed_grid_comparison": "addressed", "equal_optimization_adequacy": "not_established",
                             "fresh_validation": "pending_compatible_data"},
              "provenance": {"protocol_sha256": digest(PROTOCOL), "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in source_files},
                             "dependencies": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]},
                             "single_thread_reconstruction": True}}
    write_reports(result, predictions, audit_rows, costs, reports)
    print(f"Saved {len(folds)} paired family comparisons; no new winner selected", flush=True)
    return result


if __name__ == "__main__":
    run_review()
