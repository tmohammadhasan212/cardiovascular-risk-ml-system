"""Native missingness handling, isolated selection and predeclared holdout gate."""

import builtins
import io
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.config import settings
from src.data.multicenter import model_xy
from src.models import native_missingness as study
from src.models.missingness_study import source_partitions


def test_empty_guard_is_portable_in_a_fresh_python_process(tmp_path):
    guard = study.EmptyTrainingColumnGuard().fit([[np.nan, 1.], [np.nan, 2.]])
    assert type(guard).__module__ == "src.models.native_preprocessing"
    path = tmp_path / "guard.joblib"
    joblib.dump(guard, path)
    subprocess.run([sys.executable, "-c",
                    "import joblib,numpy as np,sys; g=joblib.load(sys.argv[1]); "
                    "x=g.transform([[999.,np.nan]]); assert x[0,0]==0 and np.isnan(x[0,1])", str(path)], check=True)
    with pytest.raises(ValueError, match="width"):
        guard.transform([[1.]])


def test_frozen_native_budget_and_no_early_stopping():
    protocol = study.load_protocol()
    templates = study.candidate_templates(protocol)
    assert len(templates) == 33 and len(protocol["thresholds"]) == 21
    for key, pipeline in templates.items():
        if key == protocol["reference_key"]:
            continue
        clf = pipeline.named_steps["classifier"]
        assert clf.early_stopping is False and clf.max_iter == 200
        assert clf.categorical_features == [False] * len(settings.NUMERICAL_FEATURES) + [True] * len(settings.CATEGORICAL_FEATURES)


def test_native_encoder_preserves_nan_unknown_categories_and_empty_columns():
    protocol = study.load_protocol()
    train, test = source_partitions(protocol)
    X, y = model_xy(train.iloc[:80])
    X["ca"], X["thal"] = np.nan, np.nan
    X.loc[X.index[:10], "age"] = np.nan
    pipeline = study.native_pipeline(protocol["native_candidates"][0])
    with threadpool_limits(limits=1):
        pipeline.fit(X, y)
        transformed = pipeline.named_steps["preprocessor"].transform(X)
        assert transformed.shape == (len(X), 13)
        assert np.isnan(transformed[:10, 0]).all()
        cat_start = len(settings.NUMERICAL_FEATURES)
        ordered_features = settings.NUMERICAL_FEATURES + settings.CATEGORICAL_FEATURES
        for feature in ["ca", "thal"]:
            assert np.isnan(transformed[:, ordered_features.index(feature)]).all()
        guarded = pipeline.named_steps["empty_guard"].transform(transformed)
        assert np.isnan(guarded[:10, 0]).all()
        assert (guarded[:, ordered_features.index("ca")] == 0).all()
        heldout, _ = model_xy(test.iloc[:8])
        heldout["cp"] = 999.
        encoded = pipeline.named_steps["preprocessor"].transform(heldout)
        assert np.isnan(encoded[:, cat_start + settings.CATEGORICAL_FEATURES.index("cp")]).all()
        assert np.isfinite(pipeline.predict_proba(heldout)).all()
        before = pipeline.predict_proba(heldout)
        heldout["ca"], heldout["thal"] = 9999., -9999.
        np.testing.assert_array_equal(before, pipeline.predict_proba(heldout))
        heldout["site"], heldout["target"], heldout["record_id"] = "forbidden", 999, "x"
        np.testing.assert_array_equal(before, pipeline.predict_proba(heldout))


def test_source_subsets_are_deterministic_stratified_and_exclude_other_rows():
    train, _ = source_partitions(study.load_protocol())
    source = train[train.site != "cleveland"]
    small = study.source_subset(source, .35, 42)
    assert small.index.equals(study.source_subset(source, .35, 42).index)
    assert set(small.index) <= set(source.index)
    assert not set(small.index) & set(train[train.site == "cleveland"].index)
    for key, group in source.groupby(["site", "target"]):
        count = len(small[(small.site == key[0]) & (small.target == key[1])])
        assert count == min(len(group), max(2, int(np.ceil(.35 * len(group)))))
    assert study.source_subset(source, 1., 42).equals(source)
    with pytest.raises(ValueError):
        study.source_subset(source, 0., 42)


@pytest.mark.parametrize("gain,recall,specificity,accuracy,expected", [
    (.009, 0., 0., 0., False), (.01, 0., -.02, -.01, True),
    (.02, -.001, 0., 0., False), (.02, .01, -.021, 0., False),
    (.02, .01, 0., -.011, False),
])
def test_predefined_gate_requires_all_conditions(gain, recall, specificity, accuracy, expected):
    reference = {"balanced_accuracy": .7, "recall": .8, "specificity": .6, "accuracy": .7, "roc_auc": .8}
    candidate = {**reference, "balanced_accuracy": .7 + gain, "recall": .8 + recall,
                 "specificity": .6 + specificity, "accuracy": .7 + accuracy}
    outcome = study.primary_outcome({"reference": reference, "candidate": candidate}, study.load_protocol())
    assert outcome["gate_passed"] is expected
    assert outcome["accuracy_ceiling_proven"] is False and outcome["deployment"] == "none"


def test_failed_gate_never_scores_holdout_and_source_fits_are_isolated(tmp_path, monkeypatch):
    protocol = study.load_protocol()
    train, heldout = source_partitions(protocol)
    protocol = {**protocol, "native_candidates": [{**protocol["native_candidates"][0], "max_iter": 5}], "thresholds": [.5]}
    real_evaluate, real_fit = study.evaluate, Pipeline.fit
    fits = []

    def tracked_fit(self, X, y, **kwargs):
        assert set(X.index) <= set(train.index)
        fits.append(set(X.index))
        return real_fit(self, X, y, **kwargs)

    def guarded_evaluate(bundle, frame):
        assert not set(frame.index) & set(heldout.index), "Failed gate must never score holdout"
        return real_evaluate(bundle, frame)

    def guard(opener):
        def call(file, *args, **kwargs):
            assert "/data/external/" not in str(file) and "shared_features_external_v1" not in str(file)
            return opener(file, *args, **kwargs)
        return call

    monkeypatch.setattr(study, "load_protocol", lambda: protocol)
    monkeypatch.setattr(study, "evaluate", guarded_evaluate)
    real_outcome = study.primary_outcome
    monkeypatch.setattr(study, "primary_outcome", lambda summary, p: {**real_outcome(summary, p), "gate_passed": False})
    monkeypatch.setattr(study, "learning_curves", lambda *args: (pd.DataFrame(), pd.DataFrame(), []))
    with monkeypatch.context() as patch:
        patch.setattr(Pipeline, "fit", tracked_fit)
        patch.setattr(builtins, "open", guard(builtins.open))
        patch.setattr(io, "open", guard(io.open))
        result = study.run_study(tmp_path / "reports", tmp_path / "artifacts")
    assert result["reused_holdout"] is None and result["holdout_scored"] is False
    assert len(result["nested_folds"]) == 4
    for i, fold in enumerate(result["nested_folds"], 1):
        assert set(fold["training_ids"]) in fits
        assert not set(fold["training_ids"]) & set(fold["validation_ids"])
        bundle = joblib.load(tmp_path / f"artifacts/outer_{i}/bundle.joblib")
        with threadpool_limits(limits=1):
            assert real_evaluate(bundle, train.loc[fold["validation_ids"]]) == fold["evaluations"]
