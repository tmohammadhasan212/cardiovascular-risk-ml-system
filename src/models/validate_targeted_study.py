"""Check saved selections, OOF scores, memberships and research bundles."""

import importlib.metadata
import json
import platform
import subprocess

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.models.missingness_study import ROOT, digest, source_partitions
from src.models.selection import assert_disjoint
from src.models.targeted_study import (
    ARTIFACTS, PROTOCOL, REPORTS, evaluate, load_protocol, select_pair, site_scores,
)


def check_close(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            check_close(actual[key], expected[key])
    elif isinstance(actual, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            check_close(a, b)
    elif isinstance(actual, (int, float)) and not isinstance(actual, bool):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    else:
        assert actual == expected


def validate(reports=REPORTS, artifacts=ARTIFACTS):
    protocol = load_protocol()
    train, test = source_partitions(protocol)
    result = json.loads((reports / "results.json").read_text())
    assert digest(PROTOCOL) == digest(reports / "frozen_protocol.json") == result["provenance"]["protocol_sha256"]
    for path, sha in result["provenance"]["source_hashes"].items():
        assert digest(ROOT / path) == sha, path
    scans = 0
    contexts = [(f"outer_{i}", train.loc[fold["training_ids"]], train.loc[fold["validation_ids"]],
                 fold["selection_sha256"], fold["evaluations"]) for i, fold in enumerate(result["nested_folds"], 1)]
    contexts.append(("final", train, test, result["provenance"]["final_selection_sha256"], result["reused_holdout"]))
    with threadpool_limits(limits=1):
        for name, fitted_on, excluded, sha, expected in contexts:
            directory = artifacts / name
            assert digest(directory / "selection.json") == sha
            decision = json.loads((directory / "selection.json").read_text())
            assert decision["protocol_sha256"] == digest(PROTOCOL)
            ids = set(fitted_on.index)
            assert ids == set(decision["training_ids"]) and not ids & set(test.index)
            assert_disjoint(fitted_on, excluded)
            seen = []
            for fold in decision["folds"]:
                a, b = set(fold["fit_ids"]), set(fold["validation_ids"])
                assert a | b == ids and not a & b
                assert_disjoint(fitted_on.loc[list(a)], fitted_on.loc[list(b)])
                assert not set(fitted_on.loc[list(a)].site) & set(fitted_on.loc[list(b)].site)
                seen.extend(b)
            assert len(seen) == len(ids) and set(seen) == ids
            oof = pd.read_csv(directory / "source_oof.csv")
            assert list(oof.record_id) == decision["training_ids"]
            assert oof.target.tolist() == fitted_on.target.tolist()
            assert oof.site.tolist() == fitted_on.site.tolist()
            ref_key = protocol["reference_key"]
            reference = site_scores(oof.target, oof.reference_native_prediction, oof[ref_key], oof.site)
            check_close(reference, decision["reference_oof_scores"])
            expected_pairs = {(c["key"], t) for c in protocol["candidates"] for t in protocol["thresholds"]}
            assert len(decision["scan"]) == len(expected_pairs) == 1008
            assert {(r["candidate"], r["threshold"]) for r in decision["scan"]} == expected_pairs
            for row in decision["scan"]:
                probability = oof[row["candidate"]]
                prediction = oof.reference_native_prediction if row["candidate"] == ref_key and row["threshold"] == .5 else probability >= row["threshold"]
                score = site_scores(oof.target, prediction, probability, oof.site)
                check_close(score, row["scores"])
                deltas = {k: score["macro"][k] - reference["macro"][k] for k in reference["macro"]}
                check_close(deltas, row["deltas_vs_reference"])
                feasible = all(deltas[k] >= protocol["selection_constraints"][limit] - 1e-12 for k, limit in [
                    ("recall", "minimum_macro_recall_delta"), ("specificity", "minimum_macro_specificity_delta"),
                    ("accuracy", "minimum_macro_accuracy_delta")])
                assert feasible == row["feasible"]
            assert select_pair(decision["scan"], ref_key) == decision["selected"]
            bundle = joblib.load(directory / "bundle.joblib")
            assert bundle["candidate"].memory is None and bundle["reference"].memory is None
            assert bundle["candidate_key"] == decision["selected"]["candidate"]
            assert bundle["threshold"] == decision["selected"]["threshold"]
            check_close(evaluate(bundle, excluded), expected)
            scans += len(decision["scan"])
    predictions = pd.read_csv(reports / "predictions.csv")
    errors = pd.read_csv(reports / "errors.csv")
    table = pd.read_csv(reports / "metrics.csv")
    assert len(predictions) == 1836 and len(table) == 10
    assert len(errors) == (predictions.error_type != "correct").sum()
    for _, row in table.iterrows():
        sub = predictions[(predictions.population == row.population) & (predictions.stage == row.stage)]
        if row.population == "nested_source_site":
            sub = sub[sub.site == row.site]
        assert (sub.error_type == "FP").sum() == row.fp
        assert (sub.error_type == "FN").sum() == row.fn
    assert len(pd.read_csv(reports / "holdout_reference_false_negatives.csv")) == 13
    assert len(pd.read_csv(reports / "holdout_reference_errors.csv")) == 31
    for stage in ["reference", "candidate"]:
        values = [fold["evaluations"][stage]["metrics"] for fold in result["nested_folds"]]
        for key, value in result["nested_summary"][stage].items():
            expected = sum(v["confusion_matrix"][key] for v in values) if key in ["tn", "fp", "fn", "tp"] else np.mean([v[key] for v in values])
            check_close(value, expected)
    delta = {key: result["nested_summary"]["candidate"][key] - result["nested_summary"]["reference"][key]
             for key in result["primary_outcome"]["deltas"]}
    check_close(delta, result["primary_outcome"]["deltas"])
    success = delta["balanced_accuracy"] > 1e-12 and delta["recall"] >= -1e-12 and delta["specificity"] >= -.02 - 1e-12 and delta["accuracy"] >= -.01 - 1e-12
    assert success == result["primary_outcome"]["all_conditions_met"]
    protected = ["models/deployed", "models/best_model.joblib", "models/model_metadata.json", "data/processed", "data/external",
                 "data/reports/shared_features_external_v1", "data/reports/missingness_error_reduction_v1", "data/reports/model_selection", "src/config.py"]
    assert not subprocess.check_output(["git", "diff", "--name-only", "HEAD", "--", *protected], cwd=ROOT, text=True).strip()
    evidence = {"status": "passed", "checked_model_threshold_pairs": scans, "saved_bundles_reproduced": 5,
                "prediction_rows": len(predictions), "source_site_memberships_isolated": True,
                "every_scan_score_and_constraint_recomputed_from_saved_oof": True,
                "incumbent_holdout_false_negatives": 13, "protected_paths_unchanged_from_git": True,
                "python": platform.python_version(),
                "dependencies": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]},
                "validation_source_sha256": digest(__file__),
                "primary_outcome": result["primary_outcome"], "deployment": "none"}
    (reports / "validation.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return evidence


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2))
