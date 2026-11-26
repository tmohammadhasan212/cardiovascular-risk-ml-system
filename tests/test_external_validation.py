"""Three-feature contracts, source-only nesting, frozen evaluation and uncertainty."""

import json

import joblib
import numpy as np
import pytest

pytest.importorskip("openpyxl", reason="Install requirements-external-data.txt")

from src.data.external import load_zali
from src.data.multicenter import model_xy
from src.models import external_validation as experiment
from src.models.selection import make_folds, nested_selection_cv, tune_candidates


@pytest.fixture
def partitions():
    return experiment.source_partitions(experiment.load_protocol())


def tiny_specs():
    # Small real searches exercise the same boundary code without duplicating a full run.
    specs = experiment.shared_specs()
    return {"Logistic Regression": (specs["Logistic Regression"][0], {"classifier__C": [1.]})}


def test_frozen_protocol_and_feature_order(partitions):
    train, test = partitions
    assert len(train) == 734 and len(test) == 184
    X, _ = model_xy(train, experiment.FEATURES)
    assert X.columns.tolist() == ["age", "sex", "fbs"]
    assert X.duplicated().any()  # Short signatures are retained, not treated as patient IDs.
    assert not set(train.index) & set(test.index)
    for pipe, _ in experiment.shared_specs().values():
        preprocessor = pipe.named_steps["preprocessor"]
        assert preprocessor.transformers[0][2] == ["age"]
        assert preprocessor.transformers[1][2] == ["sex", "fbs"]


@pytest.mark.parametrize("columns", [["target"], ["site"], [], ["age", "age"], ["Cath"]])
def test_feature_whitelist_rejects_leakage_and_ambiguous_inputs(partitions, columns):
    with pytest.raises(ValueError, match="approved clinical features"):
        model_xy(partitions[0], columns)


def test_nested_site_selection_never_sees_outer_or_external_ids(partitions):
    train, source_test = partitions
    nested = nested_selection_cv(train, specs=tiny_specs(), feature_columns=experiment.FEATURES, outer_by_site=True)
    assert len(nested["folds"]) == 4
    validation_ids = []
    for fold in nested["folds"]:
        outer = set(fold["outer_test_ids"])
        validation_ids.extend(outer)
        fit_sites = set(train.loc[fold["outer_train_ids"]].site)
        assert not fit_sites & set(train.loc[list(outer)].site)
        assert not outer & set(source_test.index)
        for inner in fold["selection"]["folds"]:
            inner_ids = set(inner["train_ids"]) | set(inner["validation_ids"])
            assert inner_ids == set(fold["outer_train_ids"])
            assert not inner_ids & outer
            assert not any(i.startswith("zali:") for i in inner_ids)
            assert not set(train.loc[inner["train_ids"]].site) & set(train.loc[inner["validation_ids"]].site)
    assert len(validation_ids) == len(set(validation_ids)) == 734


def test_frozen_model_evaluation_does_not_refit_on_external_data(partitions, tmp_path, monkeypatch):
    train, _ = partitions
    pipeline, decision, _ = experiment.fit_and_freeze(train, tmp_path / "reports", tmp_path / "artifacts", specs=tiny_specs())
    assert pipeline.feature_names_in_.tolist() == experiment.FEATURES
    assert (tmp_path / "artifacts/selection.json").exists()
    _, external = load_zali()
    external = external.set_index("record_id")
    external.loc[:, "age"] = 1000
    imputer = pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"]
    assert imputer.statistics_[0] == train.age.median()
    selected_before = (tmp_path / "artifacts/selection.json").read_bytes()
    monkeypatch.setattr(pipeline, "fit", lambda *a, **k: pytest.fail("External evaluation must never refit"))
    result = experiment.evaluate_frozen(pipeline, external, bootstrap_replicates=20)
    assert sum(result["metrics"]["confusion_matrix"].values()) == 303
    assert imputer.statistics_[0] == train.age.median()
    assert selected_before == (tmp_path / "artifacts/selection.json").read_bytes()
    # Restored serialized estimator has exactly three inputs, unlike the active model.
    restored = joblib.load(tmp_path / "artifacts/selected_model.joblib")
    X, _ = model_xy(external, experiment.FEATURES)
    np.testing.assert_allclose(restored.predict_proba(X), pipeline.predict_proba(X))


def test_external_label_changes_cannot_change_frozen_selection(partitions):
    train, _ = partitions
    fitted, decision = tune_candidates(train, make_folds(train, by_site=True), tiny_specs(), feature_columns=experiment.FEATURES)
    model = fitted[decision["selected_model"]]
    _, external = load_zali()
    external = external.set_index("record_id")
    first = experiment.evaluate_frozen(model, external, bootstrap_replicates=10)
    external["target"] = 1 - external.target
    second = experiment.evaluate_frozen(model, external, bootstrap_replicates=10)
    assert [r["probability"] for r in first["predictions"]] == [r["probability"] for r in second["predictions"]]
    assert decision["selected_model"] == "Logistic Regression"
    assert first["metrics"]["roc_auc"] == pytest.approx(1 - second["metrics"]["roc_auc"])


def test_bootstrap_intervals_are_seeded_and_condition_on_both_classes():
    y = np.array([0, 0, 1, 1])
    predicted = np.array([0, 0, 1, 1])
    probability = np.array([.1, .2, .8, .9])
    first = experiment.bootstrap_intervals(y, predicted, probability, replicates=50)
    assert first == experiment.bootstrap_intervals(y, predicted, probability, replicates=50)
    assert first["roc_auc"] == {"lower": 1., "upper": 1.}
    assert all(0 <= b["lower"] <= b["upper"] <= 1 for b in first.values())
    with pytest.raises(ValueError, match="both classes"):
        experiment.bootstrap_intervals(np.ones(4), predicted, probability, replicates=10)


def test_changed_frozen_input_hash_is_rejected(tmp_path, monkeypatch):
    protocol = experiment.load_protocol()
    protocol["source_cohort_sha256"] = "invalid"
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol))
    monkeypatch.setattr(experiment, "PROTOCOL", path)
    with pytest.raises(ValueError, match="Frozen protocol input changed"):
        experiment.load_protocol()


def test_reconstructed_source_must_match_frozen_learning_inputs(monkeypatch):
    raw = experiment.load_multicenter()
    raw.loc[raw.index[0], "age"] += 1
    monkeypatch.setattr(experiment, "load_multicenter", lambda: raw)
    with pytest.raises(ValueError, match="Reconstructed source differs"):
        experiment.source_partitions(experiment.load_protocol())
