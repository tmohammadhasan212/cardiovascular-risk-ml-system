"""Reload nested artifacts, validate memberships, and reproduce representative fits."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import settings
from src.models.evaluation_integrity import recorded_folds, validate_cv
from src.models.evaluation_review import (
    ARTIFACTS, PROTOCOL, REPORTS, build_summaries, evaluate_pipeline,
    load_protocol, run_outer, seeded_specs,
)
from src.models.missingness_study import ROOT, digest, source_partitions
from src.models.selection import rank_candidates
from src.models.validate_targeted_study import check_close


def validate():
    protocol = load_protocol()
    train, holdout = source_partitions(protocol)
    result = json.loads((REPORTS / "results.json").read_text())
    assert digest(PROTOCOL) == digest(REPORTS / "frozen_protocol.json") == result["provenance"]["protocol_sha256"]
    for path, sha in result["provenance"]["source_hashes"].items():
        assert digest(ROOT / path) == sha, path
    audit = json.loads((REPORTS / "historical_audit.json").read_text())
    for path, sha in audit["pinned_inputs"].items():
        assert digest(ROOT / path) == sha, path
    assert len(result["folds"]) == 27
    assert not result["holdout_scored"] and not result["external_scored"] and not result["deployment_changed"]
    reloaded, inner_folds_checked = 0, 0
    with threadpool_limits(limits=1):
        for fold in result["folds"]:
            directory = ARTIFACTS / fold["scheme"] / f"seed_{fold['repeat_seed']}" / f"fold_{fold['outer_fold']}"
            assert digest(directory / "selection.json") == fold["selection_sha256"]
            assert digest(directory / "bundle.joblib") == fold["bundle_sha256"]
            d = json.loads((directory / "selection.json").read_text())
            assert d["protocol_sha256"] == digest(PROTOCOL)
            assert d["training_ids"] == fold["training_ids"]
            assert not (set(fold["training_ids"]) | set(fold["validation_ids"])) & set(holdout.index)
            source, validation = train.loc[fold["training_ids"]], train.loc[fold["validation_ids"]]
            inner = recorded_folds(source, d["selection"]["folds"])
            validate_cv(source, inner, by_site=fold["scheme"] == "held_out_site",
                        forbidden_ids=set(validation.index) | set(holdout.index))
            inner_folds_checked += len(inner)
            comparison = d["selection"]["model_comparison"]
            assert len(comparison) == 7
            assert rank_candidates(comparison)[0] == fold["selected_family"] == d["selection"]["selected_model"]
            for row in comparison.values():
                assert len(row["configurations"]) == 4
                for config in row["configurations"]:
                    check_close(float(np.mean(config["fold_roc_auc"])), config["mean_roc_auc"])
                chosen = max(row["configurations"], key=lambda r: r["mean_roc_auc"])
                assert chosen["params"] == row["best_params"]
                check_close(chosen["mean_roc_auc"], row["cv_roc_auc_mean"])
            bundle = joblib.load(directory / "bundle.joblib")
            for stage in ["selected", "dummy"]:
                check_close(evaluate_pipeline(bundle[stage], validation), fold["evaluations"][stage])
                imputer = bundle[stage].named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"]
                expected = source[settings.NUMERICAL_FEATURES].median().fillna(0).to_numpy()
                np.testing.assert_array_equal(imputer.statistics_, expected)
                reloaded += 1
            assert bundle["dummy"].named_steps["classifier"].strategy == "prior"
            assert fold["evaluations"]["dummy"]["metrics"]["roc_auc"] == .5
            selected = bundle["selected"]
            for key, value in fold["best_params"].items():
                assert selected.get_params()[key] == value
            params = selected.named_steps["classifier"].get_params()
            if "random_state" in params:
                assert params["random_state"] == fold["estimator_seed"]
        for scheme in ["stratified_split", "held_out_site"]:
            subset = [f for f in result["folds"] if f["scheme"] == scheme]
            expected_seeds = protocol["stratified_stability"]["split_seeds"] if scheme == "stratified_split" else protocol["site_stability"]["estimator_seeds"]
            assert sorted({f["repeat_seed"] for f in subset}) == expected_seeds
            for seed in expected_seeds:
                group = [f for f in subset if f["repeat_seed"] == seed]
                assert len(group) == (5 if scheme == "stratified_split" else 4)
                validate_cv(train, recorded_folds(train, group, "training_ids"), by_site=scheme == "held_out_site", forbidden_ids=holdout.index)
            if scheme == "held_out_site":
                for i in range(1, 5):
                    memberships = [f["validation_ids"] for f in subset if f["outer_fold"] == i]
                    assert all(ids == memberships[0] for ids in memberships)
        # Refit two prespecified seed-42/first-fold cases; do not rerun to choose a winner.
        checks = []
        with TemporaryDirectory(prefix="cardio-eval-repro-") as temp:
            for scheme in ["stratified_split", "held_out_site"]:
                fold = next(f for f in result["folds"] if f["scheme"] == scheme and f["repeat_seed"] == 42 and f["outer_fold"] == 1)
                directory = ARTIFACTS / scheme / "seed_42/fold_1"
                d = json.loads((directory / "selection.json").read_text())
                source, validation = train.loc[fold["training_ids"]], train.loc[fold["validation_ids"]]
                inner = recorded_folds(source, d["selection"]["folds"])
                repeated = run_outer(source, validation, inner, protocol, seeded_specs(protocol, fold["estimator_seed"]),
                                     Path(temp) / scheme, by_site=scheme == "held_out_site")
                assert repeated["selection_sha256"] == fold["selection_sha256"]
                check_close(repeated["evaluations"], fold["evaluations"])
                checks.append({"scheme": scheme, "seed": 42, "fold": 1, "selection_and_evaluations_reproduced": True})
    rows, predictions, repeats, summary, stability, frequency = build_summaries(result["folds"])
    check_close(repeats, result["repeat_summaries"])
    check_close(summary, result["stability_summary"])
    assert frequency == result["selection_frequency"]
    assert len(predictions) == 8808 and len(rows) == 54 and len(stability) == 1468
    assert not set(predictions.record_id) & set(holdout.index)
    saved = pd.read_csv(REPORTS / "predictions.csv")
    pd.testing.assert_frame_equal(saved, predictions, check_exact=False, atol=1e-15, rtol=0)
    assert len(pd.read_csv(REPORTS / "errors.csv")) == (predictions.error_type != "correct").sum()
    for path, records in [("outer_metrics.csv", rows), ("stability_summary.csv", summary),
                          ("prediction_stability.csv", stability), ("selection_frequency.csv", frequency)]:
        actual = pd.read_csv(REPORTS / path)
        # Single comma-separated decision strings stay strings, never parsed as model scores.
        if path == "prediction_stability.csv":
            actual = pd.read_csv(REPORTS / path, dtype={"repeat_seeds": str, "decisions": str})
        pd.testing.assert_frame_equal(actual, pd.DataFrame(records), check_exact=False, atol=1e-12, rtol=0)
    assert "136 passed" in (REPORTS / "tests.txt").read_text()
    import subprocess
    protected = ["models/deployed", "models/multicenter", "data/processed", "data/external", "src/models/selection.py",
                 "data/reports/model_selection", "data/reports/shared_features_external_v1", "data/reports/missingness_error_reduction_v1",
                 "data/reports/targeted_error_reduction_v1", "data/reports/native_missingness_v1", "src/config.py"]
    assert not subprocess.check_output(["git", "diff", "--name-only", "HEAD", "--", *protected], cwd=ROOT, text=True).strip()
    evidence = {"status": "passed", "tests_passed": 136, "outer_evaluations": 27, "inner_folds_checked": inner_folds_checked,
                "saved_pipelines_reproduced": reloaded, "prediction_rows": len(predictions), "per_record_stability_rows": len(stability),
                "representative_full_search_refits": checks, "source_only_memberships_checked": True,
                "all_stored_inner_grid_auc_means_and_winner_rules_verified": True,
                "imputer_statistics_match_only_outer_training": True, "holdout_scored": False, "external_scored": False,
                "protected_paths_unchanged_from_git": True, "validation_source_sha256": digest(__file__),
                "completion": result["completion"]}
    (REPORTS / "validation.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    validate()
