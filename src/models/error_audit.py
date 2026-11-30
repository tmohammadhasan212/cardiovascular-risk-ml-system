"""Descriptive error slices with explicit class denominators; no model selection."""

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from src.data.multicenter import FEATURES, model_xy
from src.models.missingness_study import REPORTS as PREVIOUS_REPORTS, digest, load_protocol, metrics, source_partitions
from src.models.selection import candidate_specs, make_folds

REPORTS = PREVIOUS_REPORTS.parent / "targeted_error_reduction_v1"


def incumbent_template():
    pipeline = candidate_specs()["AdaBoost"][0]
    return pipeline.set_params(classifier__learning_rate=.5, classifier__n_estimators=100)


def prediction_rows(frame, probability, prediction=None):
    probability = np.asarray(probability)
    prediction = probability >= .5 if prediction is None else np.asarray(prediction)
    rows = frame[["record_id", "site", "target"] + FEATURES].copy()
    rows["probability"] = probability
    rows["prediction"] = prediction.astype(int)
    rows["error_type"] = np.where(rows.prediction == rows.target, "correct", np.where(rows.target == 1, "FN", "FP"))
    rows["missing_count"] = frame[FEATURES].isna().sum(axis=1)
    rows["missing_features"] = frame[FEATURES].isna().apply(lambda row: ",".join(row.index[row]), axis=1)
    return rows


def error_slices(rows):
    """Missing groups stay explicit. Rates use positive/negative subgroup denominators."""
    groups = {
        "site": rows.site.astype(str),
        "sex": rows.sex.map({0.: "0", 1.: "1"}).fillna("missing"),
        "age_band": pd.cut(rows.age, [-np.inf, 50, 60, np.inf], right=False,
                           labels=["under_50", "50_to_59", "60_plus"]).astype("string").fillna("missing"),
        "missing_count": pd.cut(rows.missing_count, [-1, 0, 3, np.inf],
                                labels=["0", "1_to_3", "4_plus"]).astype("string"),
        "ca_thal_available": (rows[["ca", "thal"]].notna().sum(axis=1)).astype(str),
        "cp": rows.cp.astype("string").fillna("missing"),
        "exang": rows.exang.astype("string").fillna("missing"),
    }
    groups.update({f"missing_{feature}": rows[feature].isna().map({True: "missing", False: "observed"}) for feature in FEATURES})
    result = []
    for dimension, values in groups.items():
        for group in sorted(values.unique()):
            subset = rows.loc[values == group]
            positives, negatives = int((subset.target == 1).sum()), int((subset.target == 0).sum())
            fn, fp = int((subset.error_type == "FN").sum()), int((subset.error_type == "FP").sum())
            result.append({"dimension": dimension, "group": str(group), "records": len(subset),
                           "positives": positives, "negatives": negatives, "fn": fn, "fp": fp,
                           "false_negative_rate": fn / positives if positives else None,
                           "false_positive_rate": fp / negatives if negatives else None})
    return result


def run_source_audit(reports=REPORTS):
    train, _ = source_partitions(load_protocol())
    probability = np.empty(len(train))
    prediction = np.empty(len(train), dtype=int)
    folds = []
    with threadpool_limits(limits=1):
        for fit, val in make_folds(train, by_site=True):
            X, y = model_xy(train.iloc[fit])
            fitted = clone(incumbent_template()).fit(X, y)
            heldout, _ = model_xy(train.iloc[val])
            probability[val] = fitted.predict_proba(heldout)[:, 1]
            prediction[val] = fitted.predict(heldout)
            folds.append({"fit_ids": train.iloc[fit].index.tolist(), "validation_ids": train.iloc[val].index.tolist()})
    rows = prediction_rows(train, probability, prediction)
    result = {"population": "734 source training rows, leave-one-site-out predictions",
              "interpretation": "Fixed incumbent specification was originally chosen using these training rows; this is a conditional descriptive diagnostic, not an independent selection estimate.",
              "holdout_policy": "No 184-row error slices are inspected to design the next search.",
              "metrics": metrics(train.target, prediction, probability), "folds": folds,
              "slices": error_slices(rows), "source_cohort_sha256": load_protocol()["source_cohort_sha256"],
              "source_file_sha256": digest(__file__)}
    reports.mkdir(parents=True, exist_ok=True)
    rows.to_csv(reports / "source_audit_predictions.csv", index=False)
    rows[rows.error_type != "correct"].to_csv(reports / "source_audit_errors.csv", index=False)
    pd.DataFrame(result["slices"]).to_csv(reports / "source_audit_slices.csv", index=False)
    (reports / "source_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    result = run_source_audit()
    print(pd.DataFrame(result["slices"]).query("dimension in ['site', 'missing_count', 'sex', 'cp', 'exang']").to_string(index=False))
