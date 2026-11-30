"""Data provenance, invalid labels, duplicate overlap, and fold leakage checks."""

import json

import numpy as np
import pandas as pd
import pytest

from src.data.download import MANIFEST, RAW_DIR, download_dataset
from src.data.multicenter import (
    FEATURES, combined_split, feature_keys, harmonize, leave_one_site_out,
    load_multicenter, model_xy, prepare_cohort, validate_target,
)
from src.data.preprocessing import build_preprocessor
from src.data.loading import load_raw_dataset
from src.config import settings


@pytest.fixture
def cohort():
    return prepare_cohort(harmonize(load_multicenter())[0])[0]


def test_official_counts_and_provenance():
    raw = load_multicenter()
    assert len(raw) == 920
    assert raw.index.is_unique
    assert raw.groupby("site").size().to_dict() == {
        "cleveland": 303, "hungarian": 294, "switzerland": 123, "va": 200,
    }
    assert raw.groupby("site").target.sum().to_dict() == {
        "cleveland": 139, "hungarian": 106, "switzerland": 115, "va": 149,
    }
    assert raw.source_file.notna().all()


def test_original_cleveland_matches_official_source_order():
    original = pd.read_csv(settings.RAW_DATA_PATH, na_values=["?"])
    official = load_multicenter().query("site == 'cleveland'")[FEATURES + ["num"]]
    pd.testing.assert_frame_equal(original.reset_index(drop=True),
                                  official.reset_index(drop=True), check_dtype=False)


@pytest.mark.parametrize("bad", [np.nan, -1, 5, .5, np.inf, "bad"])
def test_invalid_target_fails_before_binarization(bad):
    with pytest.raises(ValueError, match="Target"):
        validate_target(pd.Series([0, bad]))


@pytest.mark.parametrize("bad", [np.nan, -1, 5, .5, "bad"])
def test_legacy_loader_rejects_invalid_labels(tmp_path, bad):
    path = tmp_path / "bad.csv"
    frame = load_multicenter().iloc[:2][FEATURES + ["num"]].copy()
    frame["num"] = pd.Series([0, bad], index=frame.index)
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Target"):
        load_raw_dataset(path)


def test_download_rejects_corruption(tmp_path):
    manifest = json.loads(MANIFEST.read_text())
    for entry in manifest["files"]:
        (tmp_path / entry["filename"]).write_bytes((RAW_DIR / entry["filename"]).read_bytes())
    download_dataset(tmp_path)  # Verified offline cache.
    (tmp_path / manifest["files"][0]["filename"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        download_dataset(tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        load_multicenter(tmp_path)


def test_harmonization_is_explicit_and_does_not_mutate_raw():
    raw = load_multicenter().iloc[:2].copy()
    original_cp = raw.cp.iloc[0]
    raw.loc[raw.index[0], "chol"] = 0
    raw.loc[raw.index[0], "thal"] = 99
    raw.loc[raw.index[1], "oldpeak"] = -1
    clean, changes = harmonize(raw)
    assert len(changes) == 2
    assert np.isnan(clean.chol.iloc[0]) and np.isnan(clean.thal.iloc[0])
    assert raw.chol.iloc[0] == 0
    assert clean.cp.iloc[0] == original_cp
    assert clean.oldpeak.iloc[1] == -1


def test_duplicate_and_conflicting_labels_policy():
    original = load_multicenter().iloc[:2].copy()
    same = original.iloc[[0]].copy()
    same.index = ["duplicate"]
    same["record_id"] = "duplicate"
    conflict = original.iloc[[1]].copy()
    conflict.index = ["conflict"]
    conflict["record_id"] = "conflict"
    conflict["target"] = 1 - conflict.target
    clean, exclusions = prepare_cohort(pd.concat([original, same, conflict]))
    assert clean.record_id.tolist() == [original.record_id.iloc[0]]
    assert exclusions["within_site_duplicate_record_ids"] == ["duplicate"]
    assert set(exclusions["conflicting_record_ids"]) == {original.record_id.iloc[1], "conflict"}


def test_combined_split_is_reproducible_and_disjoint(cohort):
    train, test = combined_split(cohort)
    again_train, again_test = combined_split(cohort)
    assert train.index.tolist() == again_train.index.tolist()
    assert test.index.tolist() == again_test.index.tolist()
    assert not set(feature_keys(train)) & set(feature_keys(test))
    assert abs(train.target.mean() - test.target.mean()) < .03
    assert list(model_xy(train)[0].columns) == FEATURES


def test_all_centers_are_held_out_and_transformable(cohort):
    folds = list(leave_one_site_out(cohort))
    assert len(folds) == 4
    for site, train, test in folds:
        assert set(test.site) == {site}
        assert site not in set(train.site)
        assert not set(train.index) & set(test.index)
        assert not set(feature_keys(train)) & set(feature_keys(test))
        X_train, _ = model_xy(train)
        X_test, _ = model_xy(test)
        preprocessor = build_preprocessor()
        transformed = preprocessor.fit_transform(X_train)
        held_out = preprocessor.transform(X_test)
        assert transformed.shape[1] == held_out.shape[1]
        assert np.isfinite(held_out).all()
        expected = X_train.iloc[:, 0].median()
        assert preprocessor.named_transformers_["num"].named_steps["imputer"].statistics_[0] == expected


def test_cross_site_match_removed_from_training_only():
    raw = load_multicenter().iloc[:2].copy()
    duplicate = raw.iloc[[0]].copy()
    duplicate.index = ["other:1"]
    duplicate["record_id"] = "other:1"
    duplicate["site"] = "other"
    cohort = pd.concat([raw, duplicate])
    site, train, test = next(f for f in leave_one_site_out(cohort) if f[0] == "other")
    assert test.record_id.tolist() == ["other:1"]
    assert train.record_id.tolist() == [raw.record_id.iloc[1]]


def test_all_missing_training_columns_are_supported():
    raw = load_multicenter().iloc[:10]
    X, _ = model_xy(raw)
    X["ca"] = np.nan
    X["thal"] = np.nan
    preprocessor = build_preprocessor()
    preprocessor.fit(X)
    transformed = preprocessor.transform(model_xy(raw)[0])
    assert transformed.shape[0] == 10
    assert np.isfinite(transformed).all()
