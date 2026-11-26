"""Missingness variants, training-only postprocessing, and protected populations."""

import builtins
import io
import json

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from src.data.multicenter import FEATURES, model_xy
from src.models.decision import MonotoneSigmoid, choose_threshold
from src.models.missingness_study import (
    evaluate_stages, fit_source, load_protocol, source_partitions, study_preprocessor, study_specs,
)


@pytest.fixture
def source():
    return source_partitions(load_protocol())


def tiny_specs():
    return {f"{feature_set}|median_mode|Logistic Regression": (
        Pipeline([("preprocessor", study_preprocessor(features, "median_mode")),
                  ("classifier", LogisticRegression(max_iter=2000, random_state=42))]), {"classifier__C": [1.]})
            for feature_set, features in load_protocol()["feature_sets"].items()}


def test_prespecified_search_has_six_variants_seven_families_four_configs():
    specs, descriptions = study_specs(load_protocol())
    assert len(specs) == len(descriptions) == 42
    assert {len(ParameterGrid(grid)) for _, grid in specs.values()} == {4}
    for key, (pipeline, grid) in specs.items():
        assert set(descriptions[key]["effective_features"]) <= set(FEATURES)
        if "classifier__class_weight" in grid:
            assert grid["classifier__class_weight"] == [None, "balanced"]


@pytest.mark.parametrize("strategy", ["median_mode", "median_mode_indicators", "scaled_knn5_mode"])
@pytest.mark.parametrize("feature_set", ["all13", "without_ca_thal"])
def test_imputation_is_train_only_and_handles_empty_columns(source, strategy, feature_set):
    train, test = source
    X, _ = model_xy(train.iloc[:30])
    X["ca"], X["thal"] = np.nan, np.nan
    X.loc[X.index[:5], "age"] = np.nan
    preprocessor = study_preprocessor(load_protocol()["feature_sets"][feature_set], strategy)
    transformed = preprocessor.fit_transform(X)
    fitted_numeric = preprocessor.named_transformers_["num"]
    if strategy == "scaled_knn5_mode":
        assert fitted_numeric.named_steps["scaler"].mean_[0] == pytest.approx(X.age.mean())
    else:
        assert fitted_numeric.named_steps["imputer"].statistics_[0] == X.age.median()
    heldout, _ = model_xy(test.iloc[:10])
    heldout["age"] = 1000
    result = preprocessor.transform(heldout)
    assert np.isfinite(transformed).all() and np.isfinite(result).all()
    assert result.shape[1] == transformed.shape[1]
    if strategy == "scaled_knn5_mode":
        assert fitted_numeric.named_steps["scaler"].mean_[0] == pytest.approx(X.age.mean())
    else:
        assert fitted_numeric.named_steps["imputer"].statistics_[0] == X.age.median()


@pytest.mark.parametrize("strategy", ["median_mode", "median_mode_indicators", "scaled_knn5_mode"])
def test_removed_features_cannot_influence_predictions(source, strategy):
    train, test = source
    X, y = model_xy(train.iloc[:100])
    pipeline = Pipeline([("preprocessor", study_preprocessor(load_protocol()["feature_sets"]["without_ca_thal"], strategy)),
                         ("classifier", LogisticRegression(max_iter=2000))]).fit(X, y)
    heldout, _ = model_xy(test.iloc[:10])
    before = pipeline.predict_proba(heldout)
    heldout["ca"], heldout["thal"] = 9999, -9999
    np.testing.assert_array_equal(before, pipeline.predict_proba(heldout))


def test_sigmoid_is_monotone_finite_and_does_not_invert_ranking():
    p = np.linspace(.01, .99, 20)
    y = np.array([0] * 10 + [1] * 10)
    calibrator = MonotoneSigmoid().fit(p, y)
    result = calibrator.predict(np.r_[0., p, 1.])
    assert calibrator.slope_ > 0
    assert np.isfinite(result).all() and (np.diff(result) >= 0).all()
    assert ((result >= 0) & (result <= 1)).all()
    with pytest.raises(ValueError, match="both binary classes"):
        MonotoneSigmoid().fit(p, np.ones(20))


def test_threshold_uses_equal_class_criterion_and_fixed_tie_break():
    threshold, scan = choose_threshold([0, 1, 0, 1], [.2, .8, .3, .7], ["a", "a", "b", "b"])
    assert threshold == .5 and len(scan) == 81
    assert max(row["mean_site_balanced_accuracy"] for row in scan) == 1.
    assert choose_threshold([0, 1], [.5, .5], ["a", "a"])[0] == .5
    # Score the same decimal threshold that is persisted, including exact boundary ties.
    assert choose_threshold([0, 1], [.1, .3], ["a", "a"])[0] == .3


def test_source_postprocessing_excludes_validation_sites_and_never_reads_external(source, tmp_path, monkeypatch):
    train, heldout = source
    # Exercise the more restrictive three-site outer-training situation.
    outer_validation = train[train.site == "cleveland"]
    outer_train = train[train.site != "cleveland"]
    original_open, original_io_open = builtins.open, io.open

    def guarded(opener):
        def call(file, *args, **kwargs):
            name = str(file)
            assert "/data/external/" not in name and "shared_features_external_v1" not in name
            return opener(file, *args, **kwargs)
        return call

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", guarded(original_open))
        patch.setattr(io, "open", guarded(original_io_open))
        control, candidate, calibrator, decision = fit_source(outer_train, tiny_specs(), tmp_path)
    outer_ids = set(outer_validation.index) | set(heldout.index)
    for fold in decision["postprocessing"]["folds"]:
        local = set(fold["fit_ids"])
        validation = set(fold["validation_ids"])
        assert not local & validation and not (local | validation) & outer_ids
        assert not set(outer_train.loc[list(local)].site) & set(outer_train.loc[list(validation)].site)
        for inner in fold["calibration_oof_folds"]:
            assert set(inner["fit_ids"]) | set(inner["validation_ids"]) == local
            assert not (set(inner["fit_ids"]) | set(inner["validation_ids"])) & validation
    assert set(row["record_id"] for row in decision["postprocessing"]["source_oof"]) == set(outer_train.index)
    snapshot = (tmp_path / "selection.json").read_bytes()
    monkeypatch.setattr(candidate, "fit", lambda *a, **k: pytest.fail("Evaluation must not refit"))
    monkeypatch.setattr(control, "fit", lambda *a, **k: pytest.fail("Evaluation must not refit"))
    stages = evaluate_stages(control, candidate, calibrator, decision["postprocessing"]["threshold"], outer_validation)
    assert all(sum(stage["metrics"]["confusion_matrix"].values()) == len(outer_validation) for stage in stages.values())
    assert (tmp_path / "selection.json").read_bytes() == snapshot
    restored = joblib.load(tmp_path / "bundle.joblib")
    assert restored["candidate"].memory is None
    restored_stages = evaluate_stages(restored["control"], restored["candidate"], restored["calibrator"], restored["threshold"], outer_validation)
    assert restored_stages == stages
