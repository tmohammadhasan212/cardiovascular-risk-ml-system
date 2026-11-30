"""Validated UCI multi-center ingestion, quality audit, and leakage-safe partitions.

Keep original UCI encodings: cp=1..4, slope=1..3, thal=3/6/7.
No imputation, scaling, or feature selection is performed here.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import settings
from src.data.download import MANIFEST, RAW_DIR, verify_bytes
from src.data.validation import validate_target

FEATURES = settings.ALL_FEATURE_COLUMNS
DOMAINS = {
    "sex": {0, 1}, "cp": {1, 2, 3, 4}, "fbs": {0, 1},
    "restecg": {0, 1, 2}, "exang": {0, 1}, "slope": {1, 2, 3},
    "ca": {0, 1, 2, 3}, "thal": {3, 6, 7},
}


def load_multicenter(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    manifest = json.loads(MANIFEST.read_text())
    frames = []
    for entry in manifest["files"]:
        path = Path(raw_dir) / entry["filename"]
        verify_bytes(path.read_bytes(), entry["sha256"], entry["filename"])
        frame = pd.read_csv(path, header=None, na_values=["?"], skipinitialspace=True)
        if frame.shape != (entry["rows"], 14):
            raise ValueError(f"Unexpected shape for {path}: {frame.shape}")
        frame.columns = FEATURES + ["num"]
        frame["num"] = validate_target(frame["num"])
        for col in FEATURES:
            # Unexpected tokens are errors, never silently made missing.
            frame[col] = pd.to_numeric(frame[col], errors="raise").astype(float)
        frame["target"] = (frame["num"] > 0).astype(int)
        frame["site"] = entry["site"]
        frame["source_file"] = entry["filename"]
        frame["source_row"] = np.arange(1, len(frame) + 1)
        frame["record_id"] = frame["site"] + ":" + frame["source_row"].astype(str)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).set_index("record_id", drop=False)


def harmonize(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Mask invalid domains and impossible measurements, recording every changed cell.

    In particular, zero cholesterol/BP/heart rate are treated as unavailable
    measurements. Negative oldpeak is retained: exercise ST elevation is possible.
    """
    clean = raw.copy()
    changes = []
    for col in FEATURES:
        values = clean[col]
        invalid = values.notna() & ~np.isfinite(values)
        if col in DOMAINS:
            invalid |= values.notna() & ~values.isin(DOMAINS[col])
        if col in ["age", "trestbps", "chol", "thalach"]:
            invalid |= values.notna() & (values <= 0)
        if col == "age":
            invalid |= values.notna() & ((values > 120) | (values % 1 != 0))
        for record_id in clean.index[invalid]:
            changes.append({"record_id": record_id, "feature": col,
                            "original_value": str(values.loc[record_id]),
                            "action": "set_missing", "reason": "invalid_domain_or_measurement"})
        clean.loc[invalid, col] = np.nan
    return clean, changes


def feature_keys(df: pd.DataFrame) -> pd.Series:
    """Exact feature signatures ignoring site, IDs, and labels; missing values match."""
    return df[FEATURES].apply(
        lambda row: "|".join(
            "?" if pd.isna(v) else format(0.0 if v == 0 else float(v), ".17g")
            for v in row
        ),
        axis=1,
    )


def prepare_cohort(clean: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Exclude conflicting feature groups, collapse within-site duplicates.

    Cross-site feature matches remain available for site-specific evaluation;
    partition builders explicitly remove overlap from training.
    """
    keys = feature_keys(clean)
    labels = clean["target"].groupby(keys).nunique()
    conflicting = keys.isin(labels.index[labels > 1])
    eligible = clean.loc[~conflicting].copy()
    within = eligible.duplicated(subset=["site"] + FEATURES, keep="first")
    return eligible.loc[~within].copy(), {
        "conflicting_record_ids": clean.loc[conflicting, "record_id"].tolist(),
        "within_site_duplicate_record_ids": eligible.loc[within, "record_id"].tolist(),
    }


def combined_split(cohort: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Collapse all exact feature matches before the stratified combined split."""
    unique = cohort.drop_duplicates(subset=FEATURES, keep="first")
    return train_test_split(unique, test_size=test_size, random_state=seed,
                            stratify=unique["target"])


def leave_one_site_out(cohort: pd.DataFrame):
    """Yield held-out centers, removing feature matches from training, never test."""
    for site in sorted(cohort["site"].unique()):
        test = cohort.loc[cohort["site"] == site].copy()
        train = cohort.loc[cohort["site"] != site].copy()
        train = train.loc[~feature_keys(train).isin(set(feature_keys(test)))]
        train = train.drop_duplicates(subset=FEATURES, keep="first")
        yield site, train, test


def model_xy(frame: pd.DataFrame, feature_columns=None):
    """Whitelist features: site, provenance and original disease stage cannot leak."""
    columns = FEATURES if feature_columns is None else list(feature_columns)
    if not columns or len(columns) != len(set(columns)) or not set(columns) <= set(FEATURES):
        raise ValueError("Model inputs must be a nonempty unique subset of approved clinical features")
    return frame[columns].copy(), frame["target"].copy()


def audit_dataset(raw: pd.DataFrame, clean: pd.DataFrame, changes: list[dict], exclusions: dict) -> dict:
    sites = {}
    for site, frame in clean.groupby("site", sort=True):
        original = raw.loc[frame.index]
        numeric = frame[FEATURES]
        q1, q3 = numeric.quantile(.25), numeric.quantile(.75)
        outliers = ((numeric < q1 - 1.5 * (q3 - q1)) | (numeric > q3 + 1.5 * (q3 - q1)))
        sites[site] = {
            "records": len(frame),
            "target_counts": {str(k): int(v) for k, v in frame.target.value_counts().sort_index().items()},
            "raw_missing": original[FEATURES].isna().sum().to_dict(),
            "clean_missing": numeric.isna().sum().to_dict(),
            "clean_missing_percent": (numeric.isna().mean() * 100).round(2).to_dict(),
            "feature_summary": json.loads(numeric.describe().to_json()),
            "iqr_outlier_counts": outliers[settings.NUMERICAL_FEATURES].sum().to_dict(),
            "duplicate_feature_rows": int(frame.duplicated(subset=FEATURES).sum()),
        }
    keys = feature_keys(clean)
    cross_site = clean["site"].groupby(keys).nunique()
    return {
        "raw_records": len(raw), "sites": sites, "changed_cells": changes,
        "duplicate_feature_rows": int(clean.duplicated(subset=FEATURES).sum()),
        "cross_site_matching_feature_groups": int((cross_site > 1).sum()),
        "exclusions": exclusions,
        "outlier_policy": "IQR flags are descriptive only; no outlier deletion or clipping.",
    }
