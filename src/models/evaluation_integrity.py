"""Strict evaluation-membership validation and audit of historical research runs."""

import json

import numpy as np
import pandas as pd

from src.models.missingness_study import ROOT, digest, load_protocol, source_partitions
from src.models.selection import assert_disjoint

REPORTS = ROOT / "data/reports/evaluation_review_v1"


def validate_split(frame, fit, validation, *, by_site=False, forbidden_ids=()):
    if not frame.index.is_unique:
        raise ValueError("Population record IDs must be unique")
    indices = []
    for raw in [fit, validation]:
        values = np.asarray(raw)
        if values.ndim != 1 or values.dtype.kind not in "iu" or not len(values):
            raise ValueError("Fold positions must be nonempty one-dimensional integers")
        if len(set(values.tolist())) != len(values) or (values < 0).any() or (values >= len(frame)).any():
            raise ValueError("Duplicate or out-of-range fold positions")
        indices.append(values)
    fit, validation = indices
    if set(fit) & set(validation) or set(fit) | set(validation) != set(range(len(frame))):
        raise ValueError("Fold must be a disjoint complete partition")
    a, b = frame.iloc[fit], frame.iloc[validation]
    assert_disjoint(a, b)
    if (set(a.index) | set(b.index)) & set(forbidden_ids):
        raise ValueError("Forbidden population entered evaluation folds")
    if a.target.nunique() != 2 or b.target.nunique() != 2:
        raise ValueError("Both classes required in fit and validation")
    if by_site and set(a.site) & set(b.site):
        raise ValueError("Source centers overlap in a grouped split")


def validate_cv(frame, folds, *, by_site=False, forbidden_ids=()):
    if len(folds) < 2:
        raise ValueError("At least two evaluation folds are required")
    seen = []
    for fit, validation in folds:
        validate_split(frame, fit, validation, by_site=by_site, forbidden_ids=forbidden_ids)
        seen.extend(np.asarray(validation).tolist())
    if sorted(seen) != list(range(len(frame))):
        raise ValueError("Validation folds must cover each population row exactly once per repeat")


def recorded_folds(frame, records, fit_key="train_ids", validation_key="validation_ids"):
    folds = []
    for record in records:
        fit_ids, validation_ids = record[fit_key], record[validation_key]
        if len(fit_ids) != len(set(fit_ids)) or len(validation_ids) != len(set(validation_ids)):
            raise ValueError("Repeated recorded membership IDs")
        fit, validation = frame.index.get_indexer(fit_ids), frame.index.get_indexer(validation_ids)
        if (fit < 0).any() or (validation < 0).any():
            raise ValueError("Unknown recorded membership IDs")
        folds.append((fit, validation))
    return folds


def audit_history(reports=REPORTS):
    train, holdout = source_partitions(load_protocol())
    cohort = pd.concat([train, holdout])
    records, inputs = [], {}
    for name in ["combined", "leave_out_cleveland", "leave_out_hungarian", "leave_out_switzerland", "leave_out_va"]:
        path = ROOT / f"data/reports/model_selection/{name}.json"
        report = json.loads(path.read_text())
        inputs[str(path.relative_to(ROOT))] = digest(path)
        a, b = cohort.loc[report["train_ids"]], cohort.loc[report["test_ids"]]
        assert_disjoint(a, b)
        grouped = name != "combined"
        if grouped and set(a.site) & set(b.site):
            raise ValueError("Historical outer site leakage")
        validate_cv(a, recorded_folds(a, report["selection"]["folds"]), by_site=grouped, forbidden_ids=b.index)
        decision_path = ROOT / f"models/multicenter/{name}/selection.json"
        frozen = json.loads(decision_path.read_text())
        assert frozen["selected_model"] == report["selection"]["selected_model"]
        assert frozen["train_ids"] == report["train_ids"]
        assert frozen["model_comparison"] == report["selection"]["model_comparison"]
        inputs[str(decision_path.relative_to(ROOT))] = digest(decision_path)
        comparison = report["selection"]["model_comparison"]
        assert len(comparison) == 7 and all(len(v["configurations"]) == 4 for v in comparison.values())
        nested_count = 0
        if report["nested_selection_cv"] is not None:
            nested = report["nested_selection_cv"]["folds"]
            outer = recorded_folds(a, nested, "outer_train_ids", "outer_test_ids")
            validate_cv(a, outer, forbidden_ids=b.index)
            for fold, (fit, val) in zip(nested, outer):
                inner_train = a.iloc[fit]
                validate_cv(inner_train, recorded_folds(inner_train, fold["selection"]["folds"]),
                            forbidden_ids=set(a.iloc[val].index) | set(b.index))
            nested_count = len(nested)
        records.append({"partition": name, "train_records": len(a), "test_records": len(b),
                        "outer_and_inner_record_feature_isolation": "passed", "site_grouped": grouped,
                        "combined_holdout_rows_used_as_training_in_this_historical_partition": len(set(a.index) & set(holdout.index)),
                        "nested_outer_folds": nested_count, "benchmark_status": "previously_exposed_historical_source"})
    result = {"status": "passed", "partitions": records, "pinned_inputs": inputs,
              "findings": [
                  "Recorded historical memberships show no record/exact-feature overlap across fit/evaluation splits; this is not proof of patient-level independence because patient IDs are unavailable.",
                  "Combined 184-row holdout was used in previous research. Historical full-cohort site experiments also included some of those rows in their own training populations. No globally pristine holdout remains.",
                  "Original upgraded combined nested estimate used one split seed; site folds are deterministic, so estimator-seed sensitivity must be separated from split-seed sensitivity.",
                  "Current README and methodology need correction of untouched-test and single-evaluation claims; original Cleveland selection is historical, not the current nested protocol.",
                  "The source-distinct 303-row external research uses only three compatible predictors and does not validate the active 13-input model. External files/performance reports are not read by this audit.",
              ], "audit_source_sha256": digest(__file__)}
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "historical_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    pd.DataFrame(records).to_csv(reports / "historical_partitions.csv", index=False)
    return result


if __name__ == "__main__":
    print(json.dumps(audit_history(), indent=2))
