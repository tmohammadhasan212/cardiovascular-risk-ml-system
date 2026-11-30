"""Exploratory inference on frozen OOF predictions, without model fitting."""

import importlib.metadata
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.models.missingness_study import ROOT, digest
from src.models.statistical_methods import METRICS, case_weights, corrected_t, holm_adjust, sign_flip, weighted_metrics

PROTOCOL = ROOT / "experiments/statistical_review_v1.json"
REPORTS = ROOT / "data/reports/statistical_review_v1"


def load_protocol():
    protocol = json.loads(PROTOCOL.read_text())
    for key in ["source_cohort", "source_partition_report", "parent_predictions", "parent_results"]:
        if digest(ROOT / protocol[key]) != protocol[key + "_sha256"]:
            raise ValueError(f"Pinned statistical input changed: {key}")
    if protocol["metrics"] != METRICS:
        raise ValueError("Metric contract changed")
    return protocol


def validate_predictions(frame, parent, protocol):
    ids, excluded = parent["training_ids"], set(parent["excluded_holdout_ids"])
    families = protocol["families"] + [protocol["dummy_family"]]
    if len(set(ids)) != protocol["training_records"] or set(frame.record_id) != set(ids) or set(frame.record_id) & excluded:
        raise ValueError("Statistical population must be exactly the734 source records")
    if (len(frame) != 35232 or set(frame.family) != set(families) or set(frame.scheme) != set(protocol["schemes"])
            or set(frame.repeat_seed) != set(protocol["seeds"])):
        raise ValueError("Incomplete model/design/repeat prediction table")
    keys = ["scheme", "repeat_seed", "outer_fold", "family", "record_id"]
    if frame.duplicated(keys).any() or not frame.target.isin([0, 1]).all() or not frame.prediction.isin([0, 1]).all():
        raise ValueError("Duplicate or invalid prediction records")
    if not np.isfinite(frame.probability).all() or not frame.probability.between(0, 1).all():
        raise ValueError("Invalid probability values")
    for name in ["site", "target"]:
        if (frame.groupby("record_id")[name].nunique() != 1).any():
            raise ValueError("Record site/target changes between models or repeats")
    for _, group in frame.groupby(["scheme", "repeat_seed", "family"]):
        if len(group) != len(ids) or set(group.record_id) != set(ids):
            raise ValueError("Each case must appear once per model/design/repeat")
    for f in parent["folds"]:
        group = frame[(frame.scheme == f["scheme"]) & (frame.repeat_seed == f["repeat_seed"]) & (frame.outer_fold == f["outer_fold"])]
        if set(group.family) != set(families) or not (group.estimator_seed == f["estimator_seed"]).all():
            raise ValueError("Fold estimator seed or family exposure changed")
        for _, rows in group.groupby("family"):
            if len(rows) != len(f["validation_ids"]) or set(rows.record_id) != set(f["validation_ids"]):
                raise ValueError("Evaluation membership differs from parent")
    expected_error = np.where(frame.target == frame.prediction, "correct", np.where(frame.target == 1, "FN", "FP"))
    if not np.array_equal(expected_error, frame.error_type):
        raise ValueError("Error labels inconsistent with native class decisions")
    return frame.drop_duplicates("record_id").set_index("record_id").loc[ids, ["site", "target"]]


def metric_draws(frame, parent, protocol, cases, counts):
    schemes, families = protocol["schemes"], protocol["families"] + [protocol["dummy_family"]]
    weights = np.vstack([np.ones((1, len(cases)), dtype=counts.dtype), counts])
    draws = np.zeros((len(schemes), len(families), len(METRICS), len(weights)))
    outer = []
    for si, scheme in enumerate(schemes):
        folds = [f for f in parent["folds"] if f["scheme"] == scheme]
        for f in folds:
            group = frame[(frame.scheme == scheme) & (frame.repeat_seed == f["repeat_seed"]) & (frame.outer_fold == f["outer_fold"])]
            for fi, family in enumerate(families):
                rows = group[group.family == family].set_index("record_id").loc[f["validation_ids"]]
                indices = cases.index.get_indexer(rows.index)
                values = weighted_metrics(rows.target, rows.prediction, rows.probability, weights[:, indices])
                expected = f["metrics"][family]
                np.testing.assert_allclose(values[0], [expected[k] for k in METRICS], rtol=0, atol=1e-10)
                draws[si, fi] += values.T / len(folds)
                site = str(rows.site.iloc[0]) if rows.site.nunique() == 1 else "mixed"
                outer.append({"scheme": scheme, "repeat_seed": f["repeat_seed"], "outer_fold": f["outer_fold"],
                              "site": site, "family": family, "n_training": len(f["training_ids"]),
                              "n_validation": len(rows), **{k: float(value) for k, value in zip(METRICS, values[0])}})
        print(f"  paired case resampling completed: {scheme}", flush=True)
    return draws, pd.DataFrame(outer)


def interval_tables(draws, protocol):
    family_rows, pair_rows = [], []
    families = protocol["families"] + [protocol["dummy_family"]]
    for si, scheme in enumerate(protocol["schemes"]):
        for fi, family in enumerate(families):
            for mi, metric in enumerate(METRICS):
                point, boot = draws[si, fi, mi, 0], draws[si, fi, mi, 1:]
                low, high = np.quantile(boot, [.025, .975])
                family_rows.append({"scheme": scheme, "family": family, "metric": metric, "estimate": float(point),
                                    "ci_low": float(low), "ci_high": float(high), "confidence_level": .95,
                                    "scope": "conditional_fixed_prediction_case_resampling", "multiplicity_adjusted": False})
        for a, b in combinations(protocol["families"], 2):
            ai, bi = families.index(a), families.index(b)
            for mi, metric in enumerate(METRICS):
                values = draws[si, ai, mi] - draws[si, bi, mi]
                low, high = np.quantile(values[1:], [.025, .975])
                pair_rows.append({"scheme": scheme, "family_a": a, "family_b": b, "metric": metric,
                                  "effect_a_minus_b": float(values[0]), "ci_low": float(low), "ci_high": float(high),
                                  "positive_favors_a": metric not in ["brier_score", "log_loss"],
                                  "scope": "conditional_paired_fixed_prediction_case_resampling", "multiplicity_adjusted": False})
    return family_rows, pair_rows


def pair_tests(outer, protocol):
    tests, centers, nulls = [], [], []
    for metric in [protocol["primary_metric"], protocol["secondary_metric"]]:
        for a, b in combinations(protocol["families"], 2):
            site = outer[outer.scheme == "held_out_site"]
            av = site[site.family == a].groupby("site")[metric].mean().sort_index()
            bv = site[site.family == b].groupby("site")[metric].mean().sort_index()
            if len(av) != 4 or not av.index.equals(bv.index):
                raise ValueError("Four aligned center contrasts required")
            delta = av - bv
            tested = sign_flip(delta.to_numpy())
            test_id = f"held_out_site|{metric}|{a}|{b}"
            tests.append({"test_id": test_id, "scheme": "held_out_site", "family_a": a, "family_b": b, "metric": metric,
                          "method": "four_center_sign_flip_sensitivity", "effect": tested["effect"], "raw_p": tested["raw_p"],
                          "units": 4, "sign_patterns": tested["sign_patterns"], "status": "exact_enumeration_assumption_dependent",
                          "ci_low": None, "ci_high": None})
            centers.extend({"test_id": test_id, "site": str(key), "seed_averaged_delta": float(value)} for key, value in delta.items())
            nulls.extend({"test_id": test_id, "sign_pattern": i, "null_mean_delta": float(v)} for i, v in enumerate(tested["null_statistics"]))
            source = outer[outer.scheme == "stratified_split"]
            av = source[source.family == a].sort_values(["repeat_seed", "outer_fold"])
            bv = source[source.family == b].sort_values(["repeat_seed", "outer_fold"])
            if len(av) != 15 or not av[["repeat_seed", "outer_fold"]].reset_index(drop=True).equals(bv[["repeat_seed", "outer_fold"]].reset_index(drop=True)):
                raise ValueError("Fifteen aligned stratified outer contrasts required")
            tested = corrected_t(av[metric].to_numpy() - bv[metric].to_numpy(), av.n_validation.to_numpy() / av.n_training.to_numpy(), protocol["alpha"])
            tests.append({"test_id": f"stratified_split|{metric}|{a}|{b}", "scheme": "stratified_split", "family_a": a, "family_b": b,
                          "metric": metric, "method": "approximate_corrected_resampled_t", **tested})
    adjusted = holm_adjust([row["raw_p"] for row in tests])
    for row, p in zip(tests, adjusted):
        row.update(holm_p=float(p), holm_reject=bool(p <= protocol["alpha"]), holm_family_size=len(tests))
    return tests, centers, nulls


def write_report(result, reports):
    lines = ["# Weakness 4: exploratory statistical analysis", "",
             "Only saved source OOF predictions are analyzed. No model fitting, tuning, new predictions or scoring on the 184 reused holdout/external cohort. Method choices were frozen after the descriptive model results had already been seen.", "",
             "## Uncertainty scopes", "",
             "- 2000 paired source-record resamples retain all models and repeats for each record, with observed site/target counts fixed. Percentile 95% intervals are conditional fixed-prediction case-resampling intervals; they omit training/site-sampling uncertainty and are not global pipeline confidence bounds.",
             "- Stratified comparisons use an approximate corrected resampled-t variance, not independent-fold SE. Its 95% difference intervals are pointwise working-model intervals, not simultaneous confidence bounds or independent future-center evidence.",
             "- Site comparisons average three seeds within each of four centers and enumerate 16 sign flips. Exact enumeration still relies on sign-exchangeability assumptions; shared training may violate them. Minimum attainable two-sided p is 0.125, so four centers cannot establish rejection at 0.05 with this test.", "",
             "## Multiple comparisons", "",
             f"All {len(result['tests'])} tests (21 pairs × 2 metrics × 2 designs) share one Holm family at alpha 0.05.", "",
             f"Adjusted rejections: site sensitivity **{result['summary']['site_holm_rejections']}**, corrected source-mixture sensitivity **{result['summary']['source_holm_rejections']}**.", "",
             "Holm adjustment does not repair invalid test assumptions; its error-control interpretation is conditional on valid input p-values. Non-rejection does not establish equality. Conditional bootstrap intervals are not used as hypothesis tests or to bypass Holm correction. No global winning algorithm or deployment change is selected."]
    rejected = [row for row in result["tests"] if row["holm_reject"]]
    if rejected:
        lines += ["", "### All adjusted rejections", "",
                  "| Design | Metric | Family A | Family B | A minus B | Holm p |",
                  "| --- | --- | --- | --- | ---: | ---: |"]
        for row in rejected:
            lines.append(f"| {row['scheme']} | {row['metric']} | {row['family_a']} | {row['family_b']} | {row['effect']:+.4f} | {row['holm_p']:.4g} |")
    lines += ["",
             "## Illustrative fixed-family contrast: AdaBoost minus Logistic Regression", "",
             "This contrast is displayed for readability; all 21 pairs are retained. Both rows are fixed-grid family procedures, not the active deployed pipeline.", "",
             "| Design | Metric | Mean difference | Raw p | Holm p | Approximate corrected 95% interval |",
             "| --- | --- | ---: | ---: | ---: | --- |"]
    for row in result["tests"]:
        if row["family_a"] == "AdaBoost" and row["family_b"] == "Logistic Regression":
            interval = "not informative from four-center sign flips" if row["ci_low"] is None else f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]"
            lines.append(f"| {row['scheme']} | {row['metric']} | {row['effect']:+.4f} | {row['raw_p']:.4g} | {row['holm_p']:.4g} | {interval} |")
    lines += ["", "## Limits and completion", "",
              "The technical statistical layer is delivered: effect sizes, paired conditional metric/difference intervals, overlap-corrected source sensitivity, low-resolution center sensitivity, multiplicity control and reproducible numeric artifacts. Reliable unconditional learning-procedure or new-center uncertainty remains unresolved by these previously inspected records.",
              "Only three split/estimator seeds and four historical centers are available. Site/target stratification fixes prevalence and can produce zero-width dummy intervals by design; that is not certainty about future populations. Inter-case training dependence and adaptive research history remain. Parametric/sign-flip assumptions are working assumptions, not verified facts.",
              "See conditional_metric_intervals.csv, conditional_pair_intervals.csv, paired_tests.csv, center_differences.csv, sign_flip_null.csv, outer_metrics.csv, bootstrap_weights.npz and bootstrap_statistics.npz. Raw/adjusted p-values, intervals and effects have different scopes and must not be combined into an unsupported clinical/superiority claim."]
    (reports / "report.md").write_text("\n".join(lines) + "\n")


def run_review(reports=REPORTS):
    protocol = load_protocol()
    parent = json.loads((ROOT / protocol["parent_results"]).read_text())
    frame = pd.read_csv(ROOT / protocol["parent_predictions"])
    cases = validate_predictions(frame, parent, protocol)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "frozen_protocol.json").write_bytes(PROTOCOL.read_bytes())
    counts = case_weights(cases.site, cases.target, protocol["bootstrap"]["resamples"], protocol["bootstrap"]["seed"])
    with threadpool_limits(limits=1):
        draws, outer = metric_draws(frame, parent, protocol, cases, counts)
    metric_intervals, pair_intervals = interval_tables(draws, protocol)
    tests, centers, nulls = pair_tests(outer, protocol)
    pd.DataFrame(metric_intervals).to_csv(reports / "conditional_metric_intervals.csv", index=False)
    pd.DataFrame(pair_intervals).to_csv(reports / "conditional_pair_intervals.csv", index=False)
    pd.DataFrame(tests).to_csv(reports / "paired_tests.csv", index=False)
    pd.DataFrame(centers).to_csv(reports / "center_differences.csv", index=False)
    pd.DataFrame(nulls).to_csv(reports / "sign_flip_null.csv", index=False)
    outer.to_csv(reports / "outer_metrics.csv", index=False)
    np.savez_compressed(reports / "bootstrap_weights.npz", case_ids=cases.index.to_numpy(dtype=str), weights=counts)
    np.savez_compressed(reports / "bootstrap_statistics.npz", schemes=np.array(protocol["schemes"]),
                        families=np.array(protocol["families"] + [protocol["dummy_family"]]), metrics=np.array(METRICS), statistics=draws)
    summary = {"source_records": len(cases), "resamples": len(counts), "metric_intervals": len(metric_intervals),
               "paired_conditional_intervals": len(pair_intervals), "paired_tests": len(tests),
               "site_holm_rejections": sum(row["holm_reject"] for row in tests if row["scheme"] == "held_out_site"),
               "source_holm_rejections": sum(row["holm_reject"] for row in tests if row["scheme"] == "stratified_split")}
    result = {"protocol": protocol, "case_ids": cases.index.tolist(), "summary": summary, "tests": tests,
              "holdout_scored": False, "external_scored": False, "models_fit": 0, "deployment_changed": False,
              "completion": {"exploratory_statistical_layer": "implemented", "unconditional_pipeline_or_new_center_coverage": "not_established"},
              "provenance": {"protocol_sha256": digest(PROTOCOL),
                             "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT / "src/models/statistical_methods.py"]},
                             "dependencies": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy"]},
                             "artifact_hashes": {name: digest(reports / name) for name in ["bootstrap_weights.npz", "bootstrap_statistics.npz"]}}}
    (reports / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    write_report(result, reports)
    print(json.dumps(summary, indent=2), flush=True)
    return result


if __name__ == "__main__":
    run_review()
