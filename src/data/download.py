"""Download only the four pinned, processed UCI cohorts (no third-party mirror)."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/dataset_manifest.json"
RAW_DIR = ROOT / "data/raw/uci"


def verify_bytes(payload: bytes, expected: str, name: str) -> None:
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {name}")


def download_dataset(destination: Path = RAW_DIR, archive: Path | None = None) -> None:
    manifest = json.loads(MANIFEST.read_text())
    destination = Path(destination)
    if archive is None and all((destination / f["filename"]).exists() for f in manifest["files"]):
        for f in manifest["files"]:
            verify_bytes((destination / f["filename"]).read_bytes(), f["sha256"], f["filename"])
        return
    if archive is None:
        with urlopen(manifest["archive_url"], timeout=60) as response:
            payload = response.read()
    else:
        payload = Path(archive).read_bytes()
    verify_bytes(payload, manifest["archive_sha256"], "UCI archive")
    # Validate every selected member before writing any file. Never extract arbitrary paths.
    with ZipFile(io.BytesIO(payload)) as zipped:
        members = {f["filename"]: zipped.read(f["filename"]) for f in manifest["files"]}
    for f in manifest["files"]:
        verify_bytes(members[f["filename"]], f["sha256"], f["filename"])
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in members.items():
        (destination / name).write_bytes(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an already downloaded official ZIP")
    args = parser.parse_args()
    download_dataset(archive=args.archive)
    print(f"Verified four UCI cohorts in {RAW_DIR}")
