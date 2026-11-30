"""Acquire pinned candidate cohorts and audit compatibility without changing training.

Statlog uses a compatible schema but is screened for exact source overlap.
Z-Alizadeh Sani remains a source-distinct candidate with incomplete compatibility.
"""

import argparse
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.data.download import ROOT, verify_bytes
from src.data.multicenter import FEATURES, feature_keys, load_multicenter
from src.data.multicenter import harmonize, prepare_cohort
from src.config import settings

MANIFEST = ROOT / "data/external/dataset_manifest.json"
RAW_DIR = ROOT / "data/external/raw"
PROCESSED_DIR = ROOT / "data/external/processed"
REPORT_DIR = ROOT / "data/reports/external_data"
ZALI_FILE = "Z-Alizadeh sani dataset.xlsx"


def entries():
    return json.loads(MANIFEST.read_text())["datasets"]


def download_candidates(raw_dir=RAW_DIR, archives=None):
    """Verify cached files or named archive members before writing; no arbitrary extraction."""
    raw_dir, archives = Path(raw_dir), archives or {}
    for entry in entries():
        destination = raw_dir / str(entry["uci_id"])
        archive = archives.get(entry["uci_id"])
        if archive is None and all((destination / f["filename"]).exists() for f in entry["files"]):
            for f in entry["files"]:
                verify_bytes((destination / f["filename"]).read_bytes(), f["sha256"], f["filename"])
            continue
        if archive is None:
            with urlopen(entry["archive_url"], timeout=60) as response:
                payload = response.read()
        else:
            payload = Path(archive).read_bytes()
        verify_bytes(payload, entry["archive_sha256"], entry["name"])
        with ZipFile(io.BytesIO(payload)) as zipped:
            members = {f["filename"]: zipped.read(f["filename"]) for f in entry["files"]}
        for f in entry["files"]:
            verify_bytes(members[f["filename"]], f["sha256"], f["filename"])
        destination.mkdir(parents=True, exist_ok=True)
        for filename, content in members.items():
            (destination / filename).write_bytes(content)


def verified_path(dataset_id, filename, raw_dir=RAW_DIR):
    entry = next(e for e in entries() if e["uci_id"] == dataset_id)
    expected = next(f["sha256"] for f in entry["files"] if f["filename"] == filename)
    path = Path(raw_dir) / str(dataset_id) / filename
    verify_bytes(path.read_bytes(), expected, filename)
    return path


def normalize_zali(frame):
    """Only explicit mappings; retain BP separately pending measurement-context review."""
    required = ["Age", "Sex", "BP", "FBS", "Cath"]
    if any(c not in frame for c in required):
        raise ValueError("Candidate missing required source columns")
    sex = frame["Sex"].map({"Male": 1, "Fmale": 0, "Female": 0})
    target = frame["Cath"].map({"Cad": 1, "Normal": 0})
    if sex.isna().any() or target.isna().any():
        raise ValueError("Unknown or missing candidate sex/target code")
    numeric = frame[["Age", "BP", "FBS"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy()).all() or (numeric <= 0).any().any():
        raise ValueError("Candidate measurements must be finite and positive")
    if ((numeric.Age % 1 != 0) | (numeric.Age > 120)).any():
        raise ValueError("Invalid candidate age")
    result = pd.DataFrame({
        "record_id": [f"zali:{i}" for i in range(1, len(frame) + 1)],
        "site": "z_alizadeh_sani", "source_file": ZALI_FILE,
        "source_row": np.arange(2, len(frame) + 2),  # Actual worksheet row (header is row 1).
        "age": numeric.Age.to_numpy(), "sex": sex.astype(int).to_numpy(),
        "bp_mm_hg": numeric.BP.to_numpy(), "fbs_mg_dl": numeric.FBS.to_numpy(),
        "fbs": (numeric.FBS > 120).astype(int).to_numpy(),
        "source_label": frame.Cath.to_numpy(), "target": target.astype(int).to_numpy(),
    })
    return result


def load_zali(raw_dir=RAW_DIR):
    path = verified_path(412, ZALI_FILE, raw_dir)
    frame = pd.read_excel(path, engine="openpyxl")
    if frame.shape != (303, 56):
        raise ValueError(f"Unexpected candidate workbook shape: {frame.shape}")
    return frame, normalize_zali(frame)


def load_statlog(raw_dir=RAW_DIR):
    path = verified_path(145, "heart.dat", raw_dir)
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape != (270, 14):
        raise ValueError(f"Unexpected Statlog shape: {frame.shape}")
    frame.columns = FEATURES + ["source_label"]
    if not frame.source_label.isin([1, 2]).all():
        raise ValueError("Statlog target must be absence=1 or presence=2")
    frame["target"] = frame.source_label.astype(int) - 1
    return frame


def overlap_audit(candidate, existing):
    """Exact 13-feature matches, with binary label agreement checked separately."""
    keys = feature_keys(existing)
    matches = {}
    for position, key in enumerate(keys):
        matches.setdefault(key, []).append(position)
    rows = []
    for position, key in enumerate(feature_keys(candidate)):
        source = candidate.iloc[position]
        matched = existing.iloc[matches.get(key, [])]
        rows.append({"candidate_row": position + 1,
                     "matched_record_ids": ";".join(matched.record_id),
                     "feature_match": len(matched) > 0,
                     "target_agreement": bool((matched.target == source.target).any()),
                     "candidate_target": int(source.target)})
    return pd.DataFrame(rows)


def run_audit(raw_dir=RAW_DIR, processed_dir=PROCESSED_DIR, reports=REPORT_DIR):
    original, zali = load_zali(raw_dir)
    statlog = load_statlog(raw_dir)
    existing = load_multicenter()
    eligible, _ = prepare_cohort(harmonize(existing)[0])
    active = json.loads(Path(settings.METADATA_PATH).read_text())
    overlap = overlap_audit(statlog, existing)
    processed_dir, reports = Path(processed_dir), Path(reports)
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    zali.to_csv(processed_dir / "z_alizadeh_sani_candidate.csv", index=False)
    overlap.to_csv(reports / "statlog_overlap.csv", index=False)
    unsupported = [c for c in FEATURES if c not in ["age", "sex", "fbs", "trestbps"]]
    result = {
        "existing_eligible_records": len(eligible), "accepted_new_training_records": 0,
        "active_model_version": active["model_version"],
        "active_model_training_records": active["training_samples"],
        "active_model_test_records": active["test_samples"],
        "source_manifest": json.loads(MANIFEST.read_text()),
        "statlog": {"records": len(statlog), "exact_feature_matches": int(overlap.feature_match.sum()),
                    "matching_labels": int(overlap.target_agreement.sum()),
                    "decision": "exclude_from_expansion_and_external_validation",
                    "reason": "All current rows exactly match existing feature vectors and binary labels."},
        "z_alizadeh_sani": {
            "records": len(zali), "source_columns": original.columns.tolist(),
            "source_shape": list(original.shape), "missing_source_cells": int(original.isna().sum().sum()),
            "full_source_duplicate_rows": int(original.duplicated().sum()),
            "target_counts": {str(k): int(v) for k, v in zali.target.value_counts().sort_index().items()},
            "target_definition": "Source Cath: Cad=1, Normal=0; CAD narrowing >=50% per UCI.",
            "sex_codes": {str(k): int(v) for k, v in original.Sex.value_counts().items()},
            "direct_or_derived_shared_features": ["age", "sex", "fbs"],
            "conditional_mapping": {"BP_to_trestbps": "mmHg agrees; resting systolic/admission context not established by the reviewed table. BP retained under its native name."},
            "unsupported_active_features": unsupported,
            "source_ranges": {c: {"min": float(original[c].min()), "max": float(original[c].max())}
                              for c in ["Age", "BP", "FBS"]},
            "decision": "retain_separately_as_source_distinct_candidate_not_poolable_with_active_13_features",
            "independence": "Donor institution differs from the four UCI sites; patient-level disjointness cannot be proven without shared identifiers. No full-schema overlap test is possible.",
            "forbidden_substitutions": {"PR": "Resting pulse is not maximum exercise heart rate.",
                                        "LDL/HDL/TG": "None is total serum cholesterol.",
                                        "St Depression": "Binary indicator is not continuous exercise oldpeak.",
                                        "Typical Chest Pain/Atypical/Nonanginal": "Separate indicators do not establish the four-class UCI cp variable.",
                                        "Cath/LAD/LCX/RCA": "Outcome or angiographic target proxies must not be used as predictors."},
        },
        "screened_not_acquired": [{"uci_id": 411, "decision": "do_not_count_as_303_additional_independent_people",
                                   "reason": "UCI describes an extension of the same named cohort with added angiographic variables.",
                                   "source": "https://archive.ics.uci.edu/dataset/411/extention+of+z+alizadeh+sani+dataset"}],
    }
    (reports / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["# External data acquisition and compatibility audit", "",
             "Generated by `python -m src.data.external`; candidate data are not added to active training.", "",
             "| Candidate | Raw rows | Finding | Accepted new training rows |",
             "| --- | ---: | --- | ---: |",
             f"| Statlog Heart | {len(statlog)} | {int(overlap.feature_match.sum())} exact feature matches; {int(overlap.target_agreement.sum())} labels agree | 0 |",
             f"| Z-Alizadeh Sani | {len(zali)} | Distinct source; incomplete 13-feature compatibility | 0 |", "",
             f"Existing eligible cohort: {len(eligible)} records. Active model {active['model_version']}: {active['training_samples']} training / {active['test_samples']} test.",
             "303 candidate records are stored separately; they are not counted as 303 extra training samples.", "",
             "## Z-Alizadeh Sani", "",
             f"Actual workbook shape: {original.shape[0]} rows × {original.shape[1]} columns including the outcome.",
             f"Binary outcome counts: {result['z_alizadeh_sani']['target_counts']}. Source missing cells: {int(original.isna().sum().sum())}; full-source duplicate rows: {int(original.duplicated().sum())}.",
             "Age and sex map directly; source spelling `Fmale` maps to female=0. FBS (mg/dL) is converted by the original UCI rule >120, retaining its continuous source value.",
             "BP is retained as bp_mm_hg; the reviewed unit table alone does not establish resting systolic timing compatible with trestbps.",
             "Unavailable active variables: " + ", ".join(unsupported) + ".", "",
             "No missing active variables are fabricated, zero-filled, or inferred from target-related findings.",
             "Short shared feature vectors cannot establish patient identity or prove independence. Source-distinct is not a patient-level deduplication guarantee.",
             "Do not run the active 13-feature model on this candidate or use it to tune the active model. A reduced-feature protocol and measurement/target review are prerequisites for any later external evaluation.", "",
             "## References", "",
             "- [UCI Statlog Heart](https://archive.ics.uci.edu/dataset/145/statlog+heart), DOI 10.24432/C57303, CC BY 4.0.",
             "- [UCI Z-Alizadeh Sani](https://archive.ics.uci.edu/dataset/412/z), DOI 10.24432/C5Q31T, CC BY 4.0.",
             "- [UCI donor metadata](https://github.com/uci-ml-repo/ucimlrepo-data/blob/master/datasets/412.json): Rajaei Cardiovascular Medical & Research Center, Tehran; legacy citation/research-use acknowledgement retained in the protocol.",
             "- [Published feature-unit table](https://www.mdpi.com/2077-0383/13/10/2868): BP in mmHg and FBS in mg/dL.",
             "- [Original dataset study](https://doi.org/10.1016/j.cmpb.2013.03.004): cite alongside dataset DOI when using the data.",
             "- [UCI extended cohort](https://archive.ics.uci.edu/dataset/411/extention+of+z+alizadeh+sani+dataset): source screening only; not acquired or counted again."]
    (reports / "audit.md").write_text("\n".join(lines) + "\n")
    print(f"Audited {len(statlog)} Statlog rows and {len(zali)} separate-schema candidate rows; eligible training/test cohort remains {len(eligible)}.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch/verify the two pinned official sources before auditing")
    args = parser.parse_args()
    if args.download:
        download_candidates()
    run_audit()
