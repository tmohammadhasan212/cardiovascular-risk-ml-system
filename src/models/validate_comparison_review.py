"""Verify all-family artifacts, paired exposure, inherited choices and predictions."""

import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data.multicenter import model_xy
from src.models.comparison_review import (
    ARTIFACTS, DUMMY, PROTOCOL, REPORTS, audit_inner_choices, load_protocol,
    preprocessing_fingerprint, summarize,
)
from src.models.evaluation_review import evaluate_pipeline
from src.models.missingness_study import ROOT, digest, source_partitions
from src.models.selection import assert_disjoint
from src.models.validate_targeted_study import check_close


def validate():
    protocol = load_protocol()
    train, holdout = source_partitions(protocol)
    parent = json.loads((ROOT / protocol["parent_results"]).read_text())
    result = json.loads((REPORTS / "results.json").read_text())
    assert digest(PROTOCOL) == digest(REPORTS / "frozen_protocol.json") == result["provenance"]["protocol_sha256"]
    for path, sha in result["provenance"]["source_hashes"].items():
        assert digest(ROOT / path) == sha
    assert len(result["folds"]) == len(parent["folds"]) == protocol["expected_outer_partitions"]
    assert not result["holdout_scored"] and not result["external_scored"] and not result["deployment_changed"]
    predictions, audit_rows, costs, models_checked, controls = [], [], [], 0, 0
    with threadpool_limits(limits=1):
        for f, old in zip(result["folds"], parent["folds"]):
            keys = ["scheme", "repeat_seed", "estimator_seed", "outer_fold"]
            metadata = {k: f[k] for k in keys}
            assert metadata == {k: old[k] for k in keys}
            assert f["training_ids"] == old["training_ids"] and f["validation_ids"] == old["validation_ids"]
            assert set(f["training_ids"]) | set(f["validation_ids"]) == set(train.index)
            assert not (set(f["training_ids"]) | set(f["validation_ids"])) & set(holdout.index)
            source, validation = train.loc[f["training_ids"]], train.loc[f["validation_ids"]]
            assert_disjoint(source, validation)
            subdir = f["scheme"] + f"/seed_{f['repeat_seed']}/fold_{f['outer_fold']}"
            parent_dir = ROOT / "models/evaluation_review_v1" / subdir
            training_decision = json.loads((parent_dir / "selection.json").read_text())
            directory = ARTIFACTS / subdir
            assert digest(directory / "comparison.json") == f["comparison_sha256"]
            assert digest(directory / "all_families.joblib") == f["bundle_sha256"]
            frozen = json.loads((directory / "comparison.json").read_text())
            assert digest(directory / "prediction_costs.json") == f["prediction_timing_sha256"]
            prediction_costs = json.loads((directory / "prediction_costs.json").read_text())
            assert frozen["protocol_sha256"] == digest(PROTOCOL)
            assert frozen["training_ids"] == f["training_ids"]
            assert frozen["parent_selection_sha256"] == old["selection_sha256"]
            assert frozen["selected_by_training_cv"] == old["selected_family"] == f["selected_by_training_cv"]
            audit = audit_inner_choices(source, training_decision, protocol, by_site=f["scheme"] == "held_out_site")
            assert audit == frozen["audit"]
            audit_rows.extend({**metadata, **r} for r in audit)
            models = joblib.load(directory / "all_families.joblib")
            assert set(models) == set(protocol["model_grids"]) | {DUMMY}
            X, _ = model_xy(source)
            fingerprints = []
            for family, model in models.items():
                value = evaluate_pipeline(model, validation)
                check_close(value["metrics"], f["metrics"][family])
                if family == f["selected_by_training_cv"]:
                    check_close(value, old["evaluations"]["selected"])
                    controls += 1
                if family == DUMMY:
                    check_close(value, old["evaluations"]["dummy"])
                    assert model.named_steps["classifier"].strategy == "prior"
                    controls += 1
                else:
                    assert model.named_steps["classifier"].get_params(deep=False) == next(r["classifier_parameters"] for r in frozen["diagnostics"] if r["family"] == family)
                    expected = training_decision["selection"]["model_comparison"][family]["best_params"]
                    assert frozen["best_params"][family] == expected
                    assert all(model.get_params()[k] == v for k, v in expected.items())
                fingerprint = preprocessing_fingerprint(model, X)
                assert fingerprint == next(r["preprocessing"] for r in frozen["diagnostics"] if r["family"] == family)
                fingerprints.append(fingerprint)
                predictions.extend({**metadata, "family": family, **p} for p in value["predictions"])
                models_checked += 1
            assert all(value == fingerprints[0] for value in fingerprints)
            for row in frozen["diagnostics"]:
                assert row["reconstruction_refits"] == 1 and row["refit_seconds"] >= 0
                assert prediction_costs[row["family"]] >= 0
                costs.append({**metadata, "family": row["family"], "refit_seconds": row["refit_seconds"],
                              "predict_seconds": prediction_costs[row["family"]],
                              "reconstruction_refits": 1, "warning_count": len(row["warnings"])})
    frame = pd.DataFrame(predictions)
    saved = pd.read_csv(REPORTS / "predictions.csv")
    assert len(frame) == 35232 and models_checked == 216 and controls == 54
    assert not set(frame.record_id) & set(holdout.index)
    assert not frame.duplicated(["scheme", "repeat_seed", "outer_fold", "family", "record_id"]).any()
    for _, group in frame.groupby(["scheme", "repeat_seed", "family"]):
        assert len(group) == 734 and set(group.record_id) == set(train.index)
    pd.testing.assert_frame_equal(frame, saved, check_exact=False, atol=1e-15, rtol=0)
    assert len(pd.read_csv(REPORTS / "errors.csv")) == (frame.error_type != "correct").sum()
    repeat_rows, summary, pairs = summarize(result["folds"])
    check_close(repeat_rows, result["repeat_summary"])
    check_close(summary, result["family_summary"])
    for path, rows in [("repeat_metrics.csv", repeat_rows), ("family_summary.csv", summary),
                       ("paired_deltas.csv", pairs), ("search_audit.csv", audit_rows), ("refit_costs.csv", costs)]:
        dtype = {"selected_value_json": str, "grid_values_json": str} if path == "search_audit.csv" else None
        data = pd.read_csv(REPORTS / path, keep_default_na=False, dtype=dtype)
        pd.testing.assert_frame_equal(data, pd.DataFrame(rows), check_exact=False, atol=1e-12, rtol=0)
    outer = pd.read_csv(REPORTS / "outer_metrics.csv")
    assert len(outer) == 216
    for _, row in outer.iterrows():
        sub = frame[(frame.scheme == row.scheme) & (frame.repeat_seed == row.repeat_seed) & (frame.outer_fold == row.outer_fold) & (frame.family == row.family)]
        assert (sub.error_type == "FP").sum() == row.fp and (sub.error_type == "FN").sum() == row.fn
    endpoints = pd.DataFrame(audit_rows).groupby(["scheme", "family"], as_index=False).agg(
        partitions=("endpoint_hit", "size"), endpoint_hits=("endpoint_hit", "sum"),
        first_value_hits=("first_listed_value", "sum"), last_value_hits=("last_listed_value", "sum"))
    pd.testing.assert_frame_equal(endpoints, pd.read_csv(REPORTS / "grid_endpoints.csv"))
    assert "148 passed" in (REPORTS / "tests.txt").read_text()
    import subprocess
    protected = ["models/deployed", "models/multicenter", "models/evaluation_review_v1", "data/processed", "data/external",
                 "src/models/selection.py", "src/models/evaluation_review.py", "src/config.py", "data/reports/evaluation_review_v1",
                 "data/reports/model_selection", "data/reports/native_missingness_v1", "data/reports/targeted_error_reduction_v1"]
    assert not subprocess.check_output(["git", "diff", "--name-only", "HEAD", "--", *protected], cwd=ROOT, text=True).strip()
    evidence = {"status": "passed", "tests_passed": 148, "outer_partitions": 27, "families": 7, "dummy_models": 27,
                "pipelines_reloaded_and_evaluations_reproduced": models_checked, "parent_selected_and_dummy_controls_reproduced": controls,
                "native_prediction_records": len(frame), "same_preprocessed_training_matrix_across_families_and_dummy": True,
                "all_inner_choices_grids_and_shared_memberships_audited": True, "paired_rows": len(pairs),
                "no_new_search_or_threshold_tuning": True, "equal_cpu_or_optimization_adequacy_claimed": False,
                "holdout_scored": False, "external_scored": False, "protected_paths_unchanged_from_git": True,
                "validation_source_sha256": digest(__file__), "completion": result["completion"]}
    (REPORTS / "validation.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    validate()
