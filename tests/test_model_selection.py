"""Selection isolation, nested membership, serialization, and report integrity."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterGrid

from src.data.multicenter import harmonize, load_multicenter, model_xy, prepare_cohort
from src.models.evaluate import compute_classification_metrics
from src.models.selection import (
    assert_disjoint, candidate_specs, evaluate_model, make_folds,
    nested_selection_cv, rank_candidates, run_partition, tune_candidates,
)


@pytest.fixture
def cohort():
    return prepare_cohort(harmonize(load_multicenter())[0])[0]


def small_specs():
    return {name: spec for name, spec in candidate_specs().items()
            if name in ["Logistic Regression", "Decision Tree"]}


def test_all_seven_families_have_same_search_budget():
    specs = candidate_specs()
    assert len(specs) == 7
    assert {len(ParameterGrid(grid)) for _, grid in specs.values()} == {4}
    assert all("preprocessor" in pipe.named_steps for pipe, _ in specs.values())


def test_selection_ignores_outer_test_scores():
    comparison = {"A": {"cv_roc_auc_mean": .8, "test_auc": 0},
                  "B": {"cv_roc_auc_mean": .7, "test_auc": 1}}
    assert rank_candidates(comparison)[0] == "A"
    comparison["B"]["cv_roc_auc_mean"] = .8
    assert rank_candidates(comparison) == ["A", "B"]


def test_training_site_folds_hold_out_whole_sites(cohort):
    training = cohort[cohort.site != "switzerland"]
    folds = make_folds(training, by_site=True)
    assert len(folds) == 3
    for fit, validation in folds:
        assert not set(training.iloc[fit].site) & set(training.iloc[validation].site)
        assert "switzerland" not in set(training.iloc[fit].site) | set(training.iloc[validation].site)


def test_nested_cv_keeps_outer_validation_out_of_all_inner_folds(cohort):
    data = cohort.iloc[:90]
    nested = nested_selection_cv(data, specs=small_specs(), outer_splits=3)
    seen = []
    for fold in nested["folds"]:
        outer_ids = set(fold["outer_test_ids"])
        seen.extend(outer_ids)
        for inner in fold["selection"]["folds"]:
            assert not outer_ids & (set(inner["train_ids"]) | set(inner["validation_ids"]))
            assert set(inner["train_ids"]) | set(inner["validation_ids"]) == set(fold["outer_train_ids"])
        assert set(fold["selection"]["model_comparison"]) == set(small_specs())
    assert len(seen) == len(set(seen)) == len(data)


def test_fitted_imputation_uses_training_values_and_roundtrips(cohort, tmp_path):
    train = cohort.iloc[:90].copy()
    train.loc[train.index[:10], "age"] = np.nan
    fitted, decision = tune_candidates(train, make_folds(train), small_specs())
    selected = fitted[decision["selected_model"]]
    median = selected.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"].statistics_[0]
    assert median == train.age.median()
    test = cohort.iloc[90:100].copy()
    test["age"] = 1000
    evaluation = evaluate_model(selected, test)
    assert selected.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"].statistics_[0] == median
    path = tmp_path / "model.joblib"
    joblib.dump(selected, path)
    X, _ = model_xy(test)
    np.testing.assert_allclose(selected.predict_proba(X), joblib.load(path).predict_proba(X))
    for row in evaluation["predictions"]:
        assert (row["error_type"] == "correct") == (row["target"] == row["prediction"])


def test_exact_feature_overlap_is_rejected(cohort):
    train = cohort.iloc[:10]
    duplicate = train.iloc[[0]].copy()
    duplicate.index = ["fake:1"]
    with pytest.raises(ValueError, match="feature overlap"):
        assert_disjoint(train, duplicate)


def test_partition_saves_seven_families_and_frozen_decision(cohort, tmp_path):
    reports, artifacts = tmp_path / "reports", tmp_path / "artifacts"
    reports.mkdir()
    result = run_partition("smoke", cohort.iloc[:90], cohort.iloc[90:110], reports, artifacts)
    decision = json.loads((artifacts / "smoke/selection.json").read_text())
    assert result["selection"]["selected_model"] == decision["selected_model"]
    assert len(result["models"]) == len(joblib.load(artifacts / "smoke/all_models.joblib")) == 7
    assert set(decision["train_ids"]).isdisjoint(result["test_ids"])
    for model in result["models"].values():
        cm = model["test"]["metrics"]["confusion_matrix"]
        assert sum(cm.values()) == 20
    assert json.loads((reports / "smoke.json").read_text())["selection"] == result["selection"]


def test_single_class_confusion_counts_and_undefined_auc():
    result = compute_classification_metrics(np.array([1, 1]), np.array([1, 1]), np.array([.8, .9]))
    assert result["confusion_matrix"] == {"tn": 0, "fp": 0, "fn": 0, "tp": 2}
    assert result["roc_auc"] is None
