"""Reproduce resampling and verify inferential numbers against SciPy references."""

import json

import numpy as np
import pandas as pd
from scipy.stats import permutation_test, t
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.models.missingness_study import ROOT, digest
from src.models.statistical_methods import case_weights
from src.models.statistical_review import (
    REPORTS, PROTOCOL, interval_tables, load_protocol, metric_draws, validate_predictions,
)


def validate():
    protocol = load_protocol()
    parent = json.loads((ROOT / protocol["parent_results"]).read_text())
    frame = pd.read_csv(ROOT / protocol["parent_predictions"])
    cases = validate_predictions(frame, parent, protocol)
    result = json.loads((REPORTS / "results.json").read_text())
    assert digest(PROTOCOL) == digest(REPORTS / "frozen_protocol.json") == result["provenance"]["protocol_sha256"]
    for path, sha in result["provenance"]["source_hashes"].items():
        assert digest(ROOT / path) == sha
    for name, sha in result["provenance"]["artifact_hashes"].items():
        assert digest(REPORTS / name) == sha
    with np.load(REPORTS / "bootstrap_weights.npz", allow_pickle=False) as saved:
        weights, ids = saved["weights"], saved["case_ids"]
    np.testing.assert_array_equal(ids, cases.index.to_numpy())
    expected_weights = case_weights(cases.site, cases.target, 2000, protocol["bootstrap"]["seed"])
    np.testing.assert_array_equal(weights, expected_weights)
    assert weights.shape == (2000, 734)
    for (site, label), sub in cases.groupby(["site", "target"]):
        indices = cases.index.get_indexer(sub.index)
        np.testing.assert_array_equal(weights[:, indices].sum(axis=1), np.full(2000, len(sub)))
    with threadpool_limits(limits=1):
        draws, outer = metric_draws(frame, parent, protocol, cases, weights)
    with np.load(REPORTS / "bootstrap_statistics.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(draws, saved["statistics"])
        assert list(saved["schemes"]) == protocol["schemes"]
        assert list(saved["families"]) == protocol["families"] + [protocol["dummy_family"]]
        assert list(saved["metrics"]) == protocol["metrics"]
    assert draws.shape == (2, 8, 9, 2001)
    metric_rows, pair_rows = interval_tables(draws, protocol)
    assert len(metric_rows) == 144 and len(pair_rows) == 378
    for name, rows in [("conditional_metric_intervals.csv", metric_rows), ("conditional_pair_intervals.csv", pair_rows)]:
        pd.testing.assert_frame_equal(pd.read_csv(REPORTS / name), pd.DataFrame(rows), check_exact=False, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(pd.read_csv(REPORTS / "outer_metrics.csv"), outer, check_exact=False, atol=1e-12, rtol=0)
    tests = result["tests"]
    assert len(tests) == 84 and len({r["test_id"] for r in tests}) == 84
    centers, nulls = pd.read_csv(REPORTS / "center_differences.csv"), pd.read_csv(REPORTS / "sign_flip_null.csv")
    for row in tests:
        assert row["family_a"] < row["family_b"] and row["holm_family_size"] == 84
        metric = row["metric"]
        a = outer[(outer.scheme == row["scheme"]) & (outer.family == row["family_a"])].sort_values(["repeat_seed", "outer_fold"])
        b = outer[(outer.scheme == row["scheme"]) & (outer.family == row["family_b"])].sort_values(["repeat_seed", "outer_fold"])
        if row["scheme"] == "held_out_site":
            delta = a.groupby("site")[metric].mean().sort_index() - b.groupby("site")[metric].mean().sort_index()
            assert len(delta) == row["units"] == 4 and row["sign_patterns"] == 16
            reference = permutation_test((delta.to_numpy(),), np.mean, permutation_type="samples", n_resamples=np.inf, alternative="two-sided")
            np.testing.assert_allclose(row["raw_p"], reference.pvalue, rtol=0, atol=1e-12)
            np.testing.assert_allclose(np.sort(nulls[nulls.test_id == row["test_id"]].null_mean_delta), np.sort(reference.null_distribution), rtol=0, atol=1e-12)
            np.testing.assert_allclose(centers[centers.test_id == row["test_id"]].seed_averaged_delta, delta, rtol=0, atol=1e-12)
            np.testing.assert_allclose(row["effect"], delta.mean(), rtol=0, atol=1e-12)
            assert row["raw_p"] >= .125 and row["ci_low"] is None and row["ci_high"] is None
        else:
            delta = a[metric].to_numpy() - b[metric].to_numpy()
            assert len(delta) == row["units"] == 15 and row["degrees_of_freedom"] == 14
            variance = np.var(delta, ddof=1)
            ratio = np.mean(a.n_validation.to_numpy() / a.n_training.to_numpy())
            se = np.sqrt((1 / len(delta) + ratio) * variance)
            np.testing.assert_allclose(row["effect"], delta.mean(), rtol=0, atol=1e-12)
            if variance > 1e-30:
                expected_p = 2 * t.sf(abs(delta.mean() / se), 14)
                expected_ci = delta.mean() + np.array([-1., 1.]) * t.ppf(.975, 14) * se
                np.testing.assert_allclose(row["raw_p"], expected_p, rtol=0, atol=1e-12)
                np.testing.assert_allclose([row["ci_low"], row["ci_high"]], expected_ci, rtol=0, atol=1e-12)
                assert row["corrected_se"] >= row["naive_se"]
            else:
                assert row["raw_p"] == 1 and row["ci_low"] is None
    # Independent stepwise Holm calculation rather than reusing the implementation.
    previous = 0.
    for rank, row in enumerate(sorted(tests, key=lambda r: r["raw_p"])):
        expected = min(1., max(previous, (84 - rank) * row["raw_p"]))
        np.testing.assert_allclose(row["holm_p"], expected, rtol=0, atol=1e-12)
        assert row["holm_reject"] == (expected <= .05)
        previous = expected
    pd.testing.assert_frame_equal(pd.read_csv(REPORTS / "paired_tests.csv"), pd.DataFrame(tests), check_exact=False, atol=1e-12, rtol=0)
    assert len(centers) == 168 and len(nulls) == 672
    # Validate resampled weighted AUCs against explicitly duplicated sklearn cases.
    for scheme in protocol["schemes"]:
        f = next(r for r in parent["folds"] if r["scheme"] == scheme and r["repeat_seed"] == 42 and r["outer_fold"] == 1)
        for family in ["AdaBoost", "Decision Tree"]:
            rows = frame[(frame.scheme == scheme) & (frame.repeat_seed == 42) & (frame.outer_fold == 1) & (frame.family == family)].set_index("record_id").loc[f["validation_ids"]]
            indices = cases.index.get_indexer(rows.index)
            from src.models.statistical_methods import weighted_metrics
            selected_weights = weights[[0, 7, 1999]][:, indices]
            actual = weighted_metrics(rows.target, rows.prediction, rows.probability, selected_weights)[:, 6]
            for value, counts in zip(actual, selected_weights):
                repeated = np.repeat(np.arange(len(rows)), counts)
                np.testing.assert_allclose(value, roc_auc_score(rows.target.to_numpy()[repeated], rows.probability.to_numpy()[repeated]), rtol=0, atol=1e-12)
    assert "166 passed" in (REPORTS / "tests.txt").read_text()
    assert "PASS: complete statistical rerun" in (REPORTS / "repeat_run.log").read_text()
    assert not result["holdout_scored"] and not result["external_scored"] and result["models_fit"] == 0
    import subprocess
    protected = ["models", "data/processed", "data/external", "data/reports/model_comparison_review_v1", "data/reports/evaluation_review_v1",
                 "data/reports/model_selection", "src/models/comparison_review.py", "src/models/evaluation_review.py", "src/config.py"]
    assert not subprocess.check_output(["git", "diff", "--name-only", "HEAD", "--", *protected], cwd=ROOT, text=True).strip()
    evidence = {"status": "passed", "tests_passed": 166, "source_records": 734, "resamples_reproduced": 2000,
                "entire_bootstrap_metric_cube_reproduced": True, "conditional_metric_intervals": 144, "conditional_pair_intervals": 378,
                "paired_tests_independently_verified": 84, "holm_family_size": 84, "center_units_per_test": 4,
                "complete_rerun_reproduced": True, "models_fit": 0, "holdout_scored": False, "external_scored": False,
                "protected_paths_unchanged_from_git": True, "validation_source_sha256": digest(__file__), "summary": result["summary"]}
    (REPORTS / "validation.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    validate()
