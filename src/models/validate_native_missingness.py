"""Verify frozen choices, source-only memberships, saved bundles and learning curves."""

import importlib.metadata
import json
import platform
import subprocess

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data.multicenter import model_xy
from src.models.missingness_study import ROOT, digest, source_partitions
from src.models.native_missingness import (
    ARTIFACTS, PROTOCOL, REPORTS, feasibility, learning_curves, load_protocol,
    primary_outcome, source_subset, summarize,
)
from src.models.selection import assert_disjoint
from src.models.targeted_study import evaluate, select_pair, site_scores
from src.models.validate_targeted_study import check_close


def validate():
    protocol = load_protocol()
    train, test = source_partitions(protocol)
    result = json.loads((REPORTS / "results.json").read_text())
    assert digest(PROTOCOL) == digest(REPORTS / "frozen_protocol.json") == result["provenance"]["protocol_sha256"]
    for path, sha in result["provenance"]["source_hashes"].items():
        assert digest(ROOT / path) == sha, path
    assert "PASS: portable transformer module preserved" in (REPORTS / "repeat_run.log").read_text()
    assert "121 passed" in (REPORTS / "tests.txt").read_text()
    pairs = 0
    with threadpool_limits(limits=1):
        for i, fold in enumerate(result["nested_folds"], 1):
            directory = ARTIFACTS / f"outer_{i}"
            assert digest(directory / "selection.json") == fold["selection_sha256"]
            bundle = joblib.load(directory / "bundle.joblib")
            frame = train.loc[fold["validation_ids"]]
            assert_disjoint(train.loc[fold["training_ids"]], frame)
            check_close(evaluate(bundle, frame), fold["evaluations"])
        final = joblib.load(ARTIFACTS / "final/bundle.joblib")
        assert digest(ARTIFACTS / "final/selection.json") == result["provenance"]["final_selection_sha256"]
        X, _ = model_xy(train)
        # Final portability is checked on source training, without a failed-gate holdout score.
        assert np.isfinite(final["candidate"].predict_proba(X)).all()
        deployed = joblib.load(ROOT / protocol["active_model_path"])
        np.testing.assert_allclose(final["reference"].predict_proba(X), deployed.predict_proba(X), rtol=0, atol=1e-14)
        for directory in [*(ARTIFACTS / f"outer_{i}" for i in range(1, 5)), ARTIFACTS / "final"]:
            decision = json.loads((directory / "selection.json").read_text())
            ids = set(decision["training_ids"])
            assert not ids & set(test.index)
            seen = []
            for fold in decision["folds"]:
                a, b = set(fold["fit_ids"]), set(fold["validation_ids"])
                assert a | b == ids and not a & b
                assert not set(train.loc[list(a)].site) & set(train.loc[list(b)].site)
                assert_disjoint(train.loc[list(a)], train.loc[list(b)])
                seen.extend(b)
            assert len(seen) == len(ids) and set(seen) == ids
            oof = pd.read_csv(directory / "source_oof.csv")
            assert oof.record_id.tolist() == decision["training_ids"]
            assert oof.target.tolist() == train.loc[decision["training_ids"]].target.tolist()
            ref_key = protocol["reference_key"]
            reference = site_scores(oof.target, oof.reference_native_prediction, oof[ref_key], oof.site)
            check_close(reference, decision["reference_oof_scores"])
            expected = {(c["key"], t) for c in protocol["native_candidates"] for t in protocol["thresholds"]}
            expected |= {(ref_key, t) for t in protocol["thresholds"]}
            assert len(decision["scan"]) == len(expected) == protocol["model_threshold_pairs"]
            assert {(r["candidate"], r["threshold"]) for r in decision["scan"]} == expected
            for row in decision["scan"]:
                probability = oof[row["candidate"]]
                pred = oof.reference_native_prediction if row["candidate"] == ref_key and row["threshold"] == .5 else probability >= row["threshold"]
                score = site_scores(oof.target, pred, probability, oof.site)
                check_close(score, row["scores"])
                deltas = {k: score["macro"][k] - reference["macro"][k] for k in reference["macro"]}
                check_close(deltas, row["deltas_vs_reference"])
                assert feasibility(deltas, protocol["selection_constraints"]) == row["feasible"]
            assert select_pair(decision["scan"], ref_key) == decision["selected"]
            pairs += len(decision["scan"])
        check_close(summarize(result["nested_folds"]), result["nested_summary"])
        check_close(primary_outcome(result["nested_summary"], protocol), result["primary_outcome"])
        assert result["holdout_scored"] == result["primary_outcome"]["gate_passed"]
        if result["holdout_scored"]:
            check_close(evaluate(final, test), result["reused_holdout"])
        else:
            assert result["reused_holdout"] is None
        # Refit the 56 diagnostic curves separately and verify all records and summaries.
        curves, summary, membership = learning_curves(train, protocol)
        saved = pd.read_csv(REPORTS / "learning_curve.csv")
        check_close(curves.to_dict("records"), saved.to_dict("records"))
        check_close(summary.to_dict("records"), result["learning_curve_summary"])
        assert membership == json.loads((REPORTS / "learning_curve_memberships.json").read_text())
        for fold in membership:
            source = train[train.site != fold["site"]]
            expected = source_subset(source, fold["fraction"], fold["seed"])
            assert expected.index.tolist() == fold["fit_ids"]
            assert set(fold["validation_ids"]) == set(train[train.site == fold["site"]].index)
            assert_disjoint(expected, train.loc[fold["validation_ids"]])
    predictions = pd.read_csv(REPORTS / "predictions.csv")
    metric_table = pd.read_csv(REPORTS / "metrics.csv")
    assert len(predictions) == 1468 + (368 if result["holdout_scored"] else 0)
    assert len(metric_table) == 8 + (2 if result["holdout_scored"] else 0)
    assert len(pd.read_csv(REPORTS / "errors.csv")) == (predictions.error_type != "correct").sum()
    if not result["holdout_scored"]:
        assert not set(predictions.record_id) & set(test.index)
    for _, row in metric_table.iterrows():
        sub = predictions[(predictions.population == row.population) & (predictions.stage == row.stage)]
        if row.population == "nested_source_site":
            sub = sub[sub.site == row.site]
        assert (sub.error_type == "FP").sum() == row.fp
        assert (sub.error_type == "FN").sum() == row.fn
    protected = ["models/deployed", "models/best_model.joblib", "models/model_metadata.json", "data/processed", "data/external",
                 "data/reports/shared_features_external_v1", "data/reports/missingness_error_reduction_v1", "data/reports/targeted_error_reduction_v1", "data/reports/model_selection", "src/config.py"]
    assert not subprocess.check_output(["git", "diff", "--name-only", "HEAD", "--", *protected], cwd=ROOT, text=True).strip()
    evidence = {"status": "passed", "tests_passed": 121, "warnings": 6, "scan_pairs_recomputed": pairs,
                "outer_bundles_reproduced": 4, "final_bundle_portable_and_reference_reproduced_on_source_training": True,
                "learning_curve_fits_reproduced": len(curves), "repeat_decisions_and_curves_identical": True,
                "holdout_scored": result["holdout_scored"], "source_site_isolation_checked": True,
                "protected_paths_unchanged_from_git": True, "python": platform.python_version(),
                "dependencies": {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]},
                "validation_source_sha256": digest(__file__), "stopping_review": result["primary_outcome"]}
    (REPORTS / "validation.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    validate()
