"""Repeated source-only nested evaluation; split and estimator sensitivity separated."""

from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.config import settings
from src.data.multicenter import model_xy
from src.data.preprocessing import build_preprocessor
from src.models.evaluation_integrity import REPORTS, validate_cv
from src.models.missingness_study import ROOT, digest, metrics, source_partitions
from src.models.selection import candidate_specs, tune_candidates

PROTOCOL = ROOT / "experiments/evaluation_review_v1.json"
ARTIFACTS = ROOT / "models/evaluation_review_v1"
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "brier_score", "log_loss"]


def load_protocol():
    protocol = json.loads(PROTOCOL.read_text())
    for name in ["source_cohort", "source_partition_report", "historical_audit"]:
        if digest(ROOT / protocol[name]) != protocol[name + "_sha256"]:
            raise ValueError(f"Pinned evaluation input changed: {name}")
    if digest(settings.MODEL_PATH) != protocol["active_model_sha256"]:
        raise ValueError("Active reference changed since protocol freeze")
    return protocol


def seeded_specs(protocol, estimator_seed):
    specs = candidate_specs()
    for family, (pipeline, _) in specs.items():
        if "random_state" in pipeline.named_steps["classifier"].get_params():
            pipeline.set_params(classifier__random_state=estimator_seed)
        specs[family] = (pipeline, protocol["model_grids"][family])
    return specs


def evaluation_folds(frame, *, by_site, n_splits=3, split_seed=42, forbidden_ids=()):
    X, y = model_xy(frame)
    splitter = LeaveOneGroupOut() if by_site else StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
    folds = list(splitter.split(X, y, frame.site)) if by_site else list(splitter.split(X, y))
    validate_cv(frame, folds, by_site=by_site, forbidden_ids=forbidden_ids)
    return folds


def evaluate_pipeline(pipeline, frame):
    X, y = model_xy(frame)
    probability, predicted = pipeline.predict_proba(X)[:, 1], pipeline.predict(X).astype(int)
    rows = [{"record_id": str(idx), "site": str(site), "target": int(t), "prediction": int(pred),
             "probability": float(prob), "error_type": "correct" if t == pred else "FN" if t else "FP"}
            for idx, site, t, pred, prob in zip(frame.index, frame.site, y, predicted, probability)]
    return {"metrics": metrics(y, predicted, probability), "predictions": rows}


def run_outer(source, validation, inner_folds, protocol, specs, directory, *, by_site=False):
    """Validation is accessed for scoring only after both artifacts are frozen."""
    validate_cv(source, inner_folds, by_site=by_site, forbidden_ids=validation.index)
    fitted, selection = tune_candidates(source, inner_folds, specs)
    selected = selection["selected_model"]
    X, y = model_xy(source)
    dummy = Pipeline([("preprocessor", build_preprocessor()), ("classifier", DummyClassifier(strategy="prior"))]).fit(X, y)
    directory.mkdir(parents=True, exist_ok=True)
    decision = {"training_ids": source.index.tolist(), "protocol_sha256": digest(PROTOCOL), "selection": selection}
    (directory / "selection.json").write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
    joblib.dump({"selected": fitted[selected], "dummy": dummy}, directory / "bundle.joblib")
    sha, bundle_sha = digest(directory / "selection.json"), digest(directory / "bundle.joblib")
    values = {"selected": evaluate_pipeline(fitted[selected], validation), "dummy": evaluate_pipeline(dummy, validation)}
    assert sha == digest(directory / "selection.json") and bundle_sha == digest(directory / "bundle.joblib")
    return {"selected_family": selected, "best_params": selection["model_comparison"][selected]["best_params"],
            "selection_sha256": sha, "bundle_sha256": bundle_sha,
            "winning_inner_cv_auc": selection["model_comparison"][selected]["cv_roc_auc_mean"], "evaluations": values}


def build_summaries(folds):
    predictions, rows, repeats = [], [], []
    for fold in folds:
        for stage, value in fold["evaluations"].items():
            m = value["metrics"]
            rows.append({"scheme": fold["scheme"], "repeat_seed": fold["repeat_seed"], "outer_fold": fold["outer_fold"],
                         "stage": stage, "selected_family": fold["selected_family"],
                         **{k: v for k, v in m.items() if k != "confusion_matrix"}, **m["confusion_matrix"]})
            predictions.extend({"scheme": fold["scheme"], "repeat_seed": fold["repeat_seed"], "outer_fold": fold["outer_fold"],
                                "stage": stage, **p} for p in value["predictions"])
    frame = pd.DataFrame(predictions)
    for scheme, seed in sorted({(f["scheme"], f["repeat_seed"]) for f in folds}):
        selected_folds = [f for f in folds if f["scheme"] == scheme and f["repeat_seed"] == seed]
        for stage in ["selected", "dummy"]:
            values = [f["evaluations"][stage]["metrics"] for f in selected_folds]
            sub = frame[(frame.scheme == scheme) & (frame.repeat_seed == seed) & (frame.stage == stage)]
            pooled = metrics(sub.target, sub.prediction, sub.probability)
            repeats.append({"scheme": scheme, "repeat_seed": seed, "stage": stage,
                            "outer_folds": len(selected_folds), "validation_records": len(sub),
                            "outer_mean": {key: float(np.mean([v[key] for v in values])) for key in METRICS},
                            "outer_sd": {key: float(np.std([v[key] for v in values])) for key in METRICS},
                            "pooled_oof": pooled})
    summary = []
    for scheme in sorted(set(frame.scheme)):
        for stage in ["selected", "dummy"]:
            values = [r for r in repeats if r["scheme"] == scheme and r["stage"] == stage]
            for key in METRICS:
                means = [r["outer_mean"][key] for r in values]
                summary.append({"scheme": scheme, "stage": stage, "metric": key, "repeats": len(means),
                                "mean": float(np.mean(means)), "sd": float(np.std(means)),
                                "min": float(min(means)), "max": float(max(means))})
    stable = []
    for (scheme, record_id), group in frame[frame.stage == "selected"].groupby(["scheme", "record_id"], sort=True):
        group = group.sort_values("repeat_seed")
        stable.append({"scheme": scheme, "record_id": record_id, "site": group.site.iloc[0], "target": int(group.target.iloc[0]),
                       "repeats": len(group), "repeat_seeds": ",".join(map(str, group.repeat_seed)),
                       "decisions": ",".join(map(str, group.prediction)),
                       "decision_disagrees": bool(group.prediction.nunique() > 1),
                       "score_min": float(group.probability.min()), "score_max": float(group.probability.max()),
                       "score_sd": float(group.probability.std(ddof=0))})
    frequency = [{"scheme": scheme, "family": family, "selected_folds": count}
                 for scheme in sorted(set(frame.scheme))
                 for family, count in sorted(Counter(f["selected_family"] for f in folds if f["scheme"] == scheme).items())]
    return rows, frame, repeats, summary, stable, frequency


def write_reports(result, reports):
    rows, predictions, repeats, summary, stability, frequency = build_summaries(result["folds"])
    result.update(repeat_summaries=repeats, stability_summary=summary, selection_frequency=frequency)
    pd.DataFrame(rows).to_csv(reports / "outer_metrics.csv", index=False)
    predictions.to_csv(reports / "predictions.csv", index=False)
    predictions[predictions.error_type != "correct"].to_csv(reports / "errors.csv", index=False)
    pd.DataFrame(stability).to_csv(reports / "prediction_stability.csv", index=False)
    pd.DataFrame(summary).to_csv(reports / "stability_summary.csv", index=False)
    pd.DataFrame(frequency).to_csv(reports / "selection_frequency.csv", index=False)
    flat = [{"scheme": r["scheme"], "repeat_seed": r["repeat_seed"], "stage": r["stage"], "outer_folds": r["outer_folds"],
             **{f"mean_outer_{k}": v for k, v in r["outer_mean"].items()},
             **{f"pooled_{k}": v for k, v in r["pooled_oof"].items() if k != "confusion_matrix"}, **r["pooled_oof"]["confusion_matrix"]} for r in repeats]
    pd.DataFrame(flat).to_csv(reports / "repeat_metrics.csv", index=False)
    (reports / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["# Weakness 2: evaluation audit and stability", "",
             "The frozen seven-family/four-config search is assessed repeatedly, not expanded to chase better scores. All 27 outer evaluations use only the 734 historical source-training records; the 184 reused holdout and external cohort are not scored.", "",
             "## Repeated nested results", "",
             "| Scheme | Stage | Mean outer AUC | Range of repeat mean AUC | Mean outer balanced accuracy |",
             "| --- | --- | ---: | --- | ---: |"]
    for scheme in sorted({s["scheme"] for s in summary}):
        for stage in ["selected", "dummy"]:
            auc = next(s for s in summary if s["scheme"] == scheme and s["stage"] == stage and s["metric"] == "roc_auc")
            ba = next(s for s in summary if s["scheme"] == scheme and s["stage"] == stage and s["metric"] == "balanced_accuracy")
            lines.append(f"| {scheme} | {stage} | {auc['mean']:.4f} | {auc['min']:.4f}–{auc['max']:.4f} | {ba['mean']:.4f} |")
    lines += ["", "Stratified scheme: split seeds 17/42/73, estimator seed fixed at 42, outer5/inner3. Site scheme: fixed four held-out centers/three inner centers, estimator seeds 17/42/73. Those two schemes assess different generalization settings and sources of variability.", "",
              "## Selection frequency", "", "| Scheme | Family | Outer selections |", "| --- | --- | ---: |"]
    lines += [f"| {r['scheme']} | {r['family']} | {r['selected_folds']} |" for r in frequency]
    lines += ["", "## Per-record decision variation", ""]
    stable = pd.DataFrame(stability)
    for scheme, sub in stable.groupby("scheme"):
        lines.append(f"- {scheme}: {int(sub.decision_disagrees.sum())}/{len(sub)} source rows receive different selected class decisions across the three repeats.")
    lines += ["", "## Completion and remaining limit", "",
              "Technical evaluation-workflow improvements are delivered: strict fold checks, whole-search nested evaluation, separate split/estimator sensitivity, a fitted dummy baseline, frozen selections/bundles, exact memberships, native predictions, reproducibility evidence and corrected current documentation.",
              "Fresh representative validation remains unavailable for the active 13-feature contract. Repeated splitting cannot make previously inspected data independent. Thus the procedural part of weakness 2 is addressed; prospective/external confirmation remains pending suitable data.",
              "No best repeat, best outer fold or post-hoc winning model is promoted. Native SVC decisions can differ from probability >=0.5. Dummy prior scores may have zero sensitivity or specificity; its within-outer-fold AUC is 0.5 when both classes are present, while pooled OOF AUC need not be.",
              "Outer folds and repeats share observations and training data. Their SD/range describes sensitivity, not an independent-sample confidence interval or a significance test. Only three seeds and four historical sites are available. Pooled OOF score metrics mix scores from separately fitted models and remain secondary.",
              "Historical memberships show no observed record/exact-feature leakage, but patient identifiers are unavailable. The original full-cohort held-out-site experiments used a different training population from this source-only review; their reported scores must not be presented as interchangeable.",
              "See historical_audit.json, repeat/outer/stability/error CSVs, saved fold decisions and validation.json. The active release, source data and historical reports are preserved."]
    (reports / "report.md").write_text("\n".join(lines) + "\n")


def run_review(reports=REPORTS, artifacts=ARTIFACTS, *, protocol=None, spec_factory=seeded_specs):
    protocol = load_protocol() if protocol is None else protocol
    train, holdout = source_partitions(protocol)
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    (reports / "frozen_protocol.json").write_bytes(PROTOCOL.read_bytes())
    folds = []
    with threadpool_limits(limits=1):
        for scheme, seeds in [("stratified_split", protocol["stratified_stability"]["split_seeds"]),
                              ("held_out_site", protocol["site_stability"]["estimator_seeds"])]:
            by_site = scheme == "held_out_site"
            for seed in seeds:
                outer = evaluation_folds(train, by_site=by_site, n_splits=protocol["stratified_stability"]["outer_folds"],
                                         split_seed=seed, forbidden_ids=holdout.index)
                estimator_seed = seed if by_site else protocol["stratified_stability"]["estimator_seed"]
                for i, (fit, val) in enumerate(outer, 1):
                    source, validation = train.iloc[fit], train.iloc[val]
                    inner_seed = 10000 + 10 * seed + i
                    inner = evaluation_folds(source, by_site=by_site, n_splits=protocol["stratified_stability"]["inner_folds"],
                                             split_seed=inner_seed, forbidden_ids=set(validation.index) | set(holdout.index))
                    directory = artifacts / scheme / f"seed_{seed}" / f"fold_{i}"
                    value = run_outer(source, validation, inner, protocol, spec_factory(protocol, estimator_seed), directory, by_site=by_site)
                    folds.append({"scheme": scheme, "repeat_seed": seed, "estimator_seed": estimator_seed,
                                  "inner_split_seed": None if by_site else inner_seed, "outer_fold": i,
                                  "training_ids": source.index.tolist(), "validation_ids": validation.index.tolist(), **value})
                    print(f"{scheme} seed {seed} fold {i}/{len(outer)}: {value['selected_family']}; outer AUC={value['evaluations']['selected']['metrics']['roc_auc']:.4f}", flush=True)
    files = [Path(__file__), ROOT / "src/models/evaluation_integrity.py", ROOT / "src/models/selection.py", ROOT / "src/models/train.py",
             ROOT / "src/data/preprocessing.py", ROOT / "src/data/multicenter.py", ROOT / "src/models/missingness_study.py", ROOT / "src/models/evaluate.py"]
    result = {"protocol": protocol, "training_ids": train.index.tolist(), "excluded_holdout_ids": holdout.index.tolist(),
              "folds": folds, "holdout_scored": False, "external_scored": False, "deployment_changed": False,
              "completion": {"technical_workflow": "implemented", "fresh_representative_validation": "pending_compatible_data"},
              "provenance": {"protocol_sha256": digest(PROTOCOL), "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in files},
                             "python": platform.python_version(), "dependencies": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]}}}
    write_reports(result, reports)
    print(f"Saved {len(folds)} nested evaluation folds to {reports}", flush=True)
    return result


if __name__ == "__main__":
    run_review()
