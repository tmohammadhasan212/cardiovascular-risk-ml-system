"""Safeguards for source-only joint selection and honest error accounting."""

import builtins
import io
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.config import settings
from src.data.multicenter import model_xy
from src.models.error_audit import error_slices, prediction_rows
from src.models.missingness_study import source_partitions
from src.models.targeted_study import (
    candidate_templates, decision_prediction, evaluate, fit_and_freeze,
    load_protocol, select_pair, site_scores,
)


def test_budget_keeps_incumbent_and_all_raw_inputs():
    protocol = load_protocol()
    templates = candidate_templates(protocol)
    assert len(templates) == 48 and len(protocol["thresholds"]) == 21
    assert len(protocol["features"]) == 13
    ref = templates[protocol["reference_key"]]
    clf = ref.named_steps["classifier"]
    assert clf.learning_rate == .5 and clf.n_estimators == 100 and clf.estimator.max_depth == 1
    assert sum("soft_vote" in key for key in templates) == 12
    assert sum("positive_1.5" in key for key in templates) == 4


def test_macro_scores_do_not_weight_large_center_more():
    result = site_scores([0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 1, 0], [.1, .9, .8, .2, .8, .2], ["a", "a", "b", "b", "b", "b"])
    assert result["macro"]["balanced_accuracy"] == .5
    assert result["fp"] == result["fn"] == 2
    with pytest.raises(ValueError, match="Both classes"):
        site_scores([0, 0], [0, 1], [.1, .9], ["a", "a"])


def test_selector_respects_constraints_before_score_and_has_reference_tie_fallback():
    def row(key, threshold, score, feasible=True):
        return {"candidate": key, "threshold": threshold, "feasible": feasible,
                "scores": {"macro": {"balanced_accuracy": score, "recall": .8, "roc_auc": .9}}}
    baseline = row("reference", .5, .8)
    assert select_pair([row("bad", .4, 1., False), baseline], "reference") == baseline
    assert select_pair([row("other", .5, .8), baseline], "reference") == baseline
    assert select_pair([baseline, row("better", .6, .81)], "reference")["candidate"] == "better"
    with pytest.raises(ValueError, match="Reference"):
        select_pair([row("bad", .5, 1., False)], "reference")


def test_native_reference_ties_preserved():
    class Native:
        def predict(self, X):
            return np.zeros(len(X), dtype=int)
    X = pd.DataFrame({"age": [50]})
    assert decision_prediction(Native(), "ref", .5, "ref", X, np.array([.5])).tolist() == [0]
    assert decision_prediction(Native(), "other", .5, "ref", X, np.array([.5])).tolist() == [1]


def test_error_slices_use_class_denominators_and_do_not_invent_zero_rates():
    train, _ = source_partitions(load_protocol())
    frame = train.iloc[:4].copy()
    frame["target"] = [1, 1, 1, 0]
    frame["site"] = ["a", "a", "a", "b"]
    frame.loc[frame.index[:3], "exang"] = np.nan
    rows = prediction_rows(frame, [.1, .2, .8, .9])
    slices = error_slices(rows)
    a = next(r for r in slices if r["dimension"] == "site" and r["group"] == "a")
    assert a["fn"] == 2 and a["positives"] == 3 and a["false_negative_rate"] == 2 / 3
    assert a["false_positive_rate"] is None
    missing = next(r for r in slices if r["dimension"] == "missing_exang" and r["group"] == "missing")
    assert missing["positives"] >= 3
    json.dumps(slices, allow_nan=False)


def test_source_selection_is_site_isolated_external_free_and_serializable(tmp_path, monkeypatch):
    protocol = load_protocol()
    train, heldout = source_partitions(protocol)
    outer = train[train.site == "cleveland"]
    source = train[train.site != "cleveland"].groupby("site", sort=True).head(30)
    templates = candidate_templates(protocol)
    templates = {key: templates[key] for key in [protocol["reference_key"], "median_mode/logistic/C0.1/positive_1.5"]}
    protocol = {**protocol, "thresholds": [.45, .5, .55]}
    original_fit = Pipeline.fit
    fits = []

    def tracked_fit(self, X, y, **kwargs):
        fits.append(set(X.index))
        assert set(X.index) <= set(source.index)
        return original_fit(self, X, y, **kwargs)

    def guard(opener):
        def checked(path, *args, **kwargs):
            assert "/data/external/" not in str(path) and "shared_features_external_v1" not in str(path)
            return opener(path, *args, **kwargs)
        return checked

    with monkeypatch.context() as patch, threadpool_limits(limits=1):
        patch.setattr(Pipeline, "fit", tracked_fit)
        patch.setattr(builtins, "open", guard(builtins.open))
        patch.setattr(io, "open", guard(io.open))
        bundle, decision = fit_and_freeze(source, protocol, templates, tmp_path)
    excluded = set(outer.index) | set(heldout.index)
    for f in decision["folds"]:
        a, b = set(f["fit_ids"]), set(f["validation_ids"])
        assert not a & b and not (a | b) & excluded
        assert not set(source.loc[list(a)].site) & set(source.loc[list(b)].site)
        assert a in fits
    assert decision["selected"]["feasible"]
    assert any(r["candidate"] == protocol["reference_key"] and r["threshold"] == .5 and r["feasible"] for r in decision["scan"])
    snapshot = (tmp_path / "selection.json").read_bytes()
    restored = joblib.load(tmp_path / "bundle.joblib")
    assert restored["candidate"].memory is None and restored["reference"].memory is None
    with monkeypatch.context() as patch, threadpool_limits(limits=1):
        patch.setattr(Pipeline, "fit", lambda *args, **kwargs: pytest.fail("Evaluation must not fit"))
        assert evaluate(bundle, outer) == evaluate(restored, outer)
    assert (tmp_path / "selection.json").read_bytes() == snapshot


def test_reference_specification_reproduces_deployed_pipeline():
    protocol = load_protocol()
    train, test = source_partitions(protocol)
    X, y = model_xy(train)
    X_test, _ = model_xy(test)
    with threadpool_limits(limits=1):
        reference = candidate_templates(protocol)[protocol["reference_key"]].fit(X, y)
        deployed = joblib.load(settings.MODEL_PATH)
        np.testing.assert_allclose(reference.predict_proba(X_test), deployed.predict_proba(X_test), rtol=0, atol=1e-14)
        np.testing.assert_array_equal(reference.predict(X_test), deployed.predict(X_test))
