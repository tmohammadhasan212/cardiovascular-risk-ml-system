"""Candidate provenance, no fabricated features, overlap, and failure checks."""

import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("openpyxl", reason="Install requirements-external-data.txt for optional candidate audits")

from src.config import settings
from src.data.external import (
    RAW_DIR, entries, download_candidates, load_statlog, load_zali,
    normalize_zali, overlap_audit, run_audit,
)
from src.data.multicenter import FEATURES, load_multicenter


def test_all_statlog_records_are_already_present_with_same_labels():
    result = overlap_audit(load_statlog(), load_multicenter())
    assert len(result) == 270
    assert result.feature_match.all() and result.target_agreement.all()
    assert result.matched_record_ids.str.startswith("cleveland:").all()


def test_label_disagreement_is_not_hidden_by_feature_matching():
    candidate = load_statlog().iloc[:2].copy()
    candidate.loc[candidate.index[0], "target"] = 1 - candidate.target.iloc[0]
    result = overlap_audit(candidate, load_multicenter())
    assert result.feature_match.all()
    assert result.target_agreement.tolist() == [False, True]


def test_zali_preserves_source_rows_and_distinct_target_definition():
    raw, clean = load_zali()
    assert raw.shape == (303, 56)
    assert clean.target.value_counts().to_dict() == {1: 216, 0: 87}
    assert clean.record_id.is_unique
    assert clean.source_row.tolist() == list(range(2, 305))
    assert clean.age.tolist() == raw.Age.tolist()
    assert clean.bp_mm_hg.tolist() == raw.BP.tolist()
    assert clean.fbs_mg_dl.tolist() == raw.FBS.tolist()
    assert set(clean.sex) == {0, 1}
    assert clean.loc[raw.Sex.eq("Fmale"), "sex"].eq(0).all()


def test_fbs_conversion_uses_original_uci_threshold():
    raw, _ = load_zali()
    frame = raw.iloc[:3].copy()
    frame["FBS"] = [119, 120, 121]
    assert normalize_zali(frame).fbs.tolist() == [0, 0, 1]


def test_missing_active_features_are_not_fabricated():
    _, clean = load_zali()
    assert set(FEATURES) & set(clean.columns) == {"age", "sex", "fbs"}
    assert not {"chol", "thalach", "oldpeak", "trestbps", "Cath", "LAD", "LCX", "RCA"} & set(clean)


@pytest.mark.parametrize("column,value", [("Cath", "unknown"), ("Cath", None),
                                            ("Sex", "unknown"), ("FBS", np.nan),
                                            ("BP", 0), ("Age", 30.5)])
def test_invalid_candidate_values_are_rejected(column, value):
    raw, _ = load_zali()
    raw = raw.iloc[:2].copy()
    raw[column] = raw[column].astype(object)
    raw.loc[raw.index[0], column] = value
    with pytest.raises((ValueError, TypeError)):
        normalize_zali(raw)


def test_cached_files_are_verified_offline_and_corruption_fails(tmp_path):
    for entry in entries():
        directory = tmp_path / str(entry["uci_id"])
        directory.mkdir()
        for f in entry["files"]:
            shutil.copyfile(RAW_DIR / str(entry["uci_id"]) / f["filename"], directory / f["filename"])
    download_candidates(tmp_path)
    (tmp_path / "145/heart.dat").write_text("corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        load_statlog(tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        download_candidates(tmp_path)


def test_audit_never_modifies_main_cohort_models_or_serving_metadata(tmp_path):
    protected = [settings.MODEL_PATH, settings.METADATA_PATH,
                 settings.BASE_DIR / "data/processed/heart_disease_multicenter.csv",
                 settings.BASE_DIR / "data/processed/splits.json"]
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    result = run_audit(processed_dir=tmp_path / "processed", reports=tmp_path / "reports")
    assert result["existing_eligible_records"] == 918
    assert result["active_model_training_records"] == 734
    assert result["accepted_new_training_records"] == 0
    assert result["z_alizadeh_sani"]["records"] == 303
    assert json.loads((tmp_path / "reports/audit.json").read_text()) == result
    assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
