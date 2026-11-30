"""Inventory delivery evidence and validate current metadata/docs, without fitting."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tomllib
from urllib.parse import unquote

from src.config import settings

ROOT = Path(__file__).resolve().parents[1]
VERSION = '2.3.0'


def main(output):
    package = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']['version']
    assert package == settings.APP_VERSION == VERSION
    scientific = json.loads((ROOT / '.ci-output/documentation/validation.json').read_text())
    assert scientific['status'] == 'passed'
    assert scientific['numeric_table_cells_checked'] == 216
    assert len(scientific['generated_reports']) == 11
    assert scientific['protected_historical_files_unchanged'] == 469
    meta = json.loads((ROOT / 'models/deployed/multicenter-app-1/metadata.json').read_text())
    assert meta['model_version'] == 'multicenter-app-1'
    assert f"| Historical holdout accuracy / ROC-AUC | {meta['test_metrics']['accuracy']:.4f} / {meta['test_metrics']['roc_auc']:.4f} |" in (ROOT / 'docs/final_handover.md').read_text()
    current = [ROOT / 'README.md', ROOT / 'CHANGELOG.md', ROOT / 'CONTEXT.md', ROOT / 'data/README.md',
               *sorted((ROOT / 'docs').glob('*.md'))]
    links = 0
    for path in current:
        for target in re.findall(r'\]\(([^)]+)\)', path.read_text()):
            target = target.split('#')[0].strip('<>')
            if not target or ':' in target or target.startswith('//'):
                continue
            assert (path.parent / unquote(target)).exists(), (str(path), target)
            links += 1
    files = set(current)
    for folder in ['docs', 'thesis', 'data/reports']:
        files.update(p for p in (ROOT / folder).rglob('*')
                     if p.is_file() and p.suffix.lower() in ['.md', '.json', '.csv', '.docx', '.pdf', '.png', '.jpg', '.txt', '.log'])
    files.add(ROOT / 'Bachelor_Final_Project_Specification.md')
    inventory = []
    for path in sorted(files):
        if 'final_release_v2_3_0' in path.parts:
            continue  # Avoid self-referential evidence hashes.
        relative = str(path.relative_to(ROOT))
        inventory.append({'path': relative, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                          'bytes': path.stat().st_size,
                          'role': 'current guide' if path in current else 'historical/saved evidence'})
    evidence = {'status': 'passed', 'software_version': VERSION, 'package_version': package,
                'model_version': meta['model_version'], 'current_local_link_targets_checked': links,
                'numeric_cells_checked': 216, 'generated_reports_reproduced': 11,
                'protected_historical_files_unchanged': 469,
                'scope': 'Saved-result replay, file inventory, current local links and version agreement; no model refit/new research scoring, external-link validation or Word/figure layout certification',
                'inventory': inventory}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'validation.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print(json.dumps({k:v for k,v in evidence.items() if k != 'inventory'}, indent=2))
    print(f'Inventoried {len(inventory)} document/report artifacts.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=ROOT / '.ci-output/final-release')
    main(parser.parse_args().output_dir)
