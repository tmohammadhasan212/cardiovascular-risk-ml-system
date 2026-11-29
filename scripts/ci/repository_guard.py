"""Reject tracked private artifacts and scan only Git-tracked files for secrets."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def private_path(name):
    path = Path(name)
    leaf = path.name.lower()
    return (leaf == '.env' or (leaf.startswith('.env.') and leaf != '.env.example')
            or any(leaf.endswith(ext) or ext + '-' in leaf for ext in ['.db', '.sqlite', '.sqlite3'])
            or path.parts[0] in ['private', 'exports']
            or leaf == 'heart_disease_classifications.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gitleaks', type=Path, default=ROOT / '.ci-tools/gitleaks')
    parser.add_argument('--output', type=Path, default=ROOT / '.ci-output')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    names = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    names = [name for name in names if name]
    forbidden = [name for name in names if private_path(name)]
    if forbidden:
        raise ValueError('Private artifacts are tracked: ' + ', '.join(forbidden))
    # Do not copy untracked user .env/history/venv files to the scanner or upload them.
    with tempfile.TemporaryDirectory(prefix='cardio-ci-tracked-') as directory:
        for name in names:
            source = ROOT / name
            if source.is_symlink():
                raise ValueError(f'Tracked symlinks require explicit review: {name}')
            target = Path(directory) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        result = subprocess.run([str(args.gitleaks.resolve()), 'dir', directory, '--no-banner',
                                 '--config=' + str(ROOT / '.gitleaks.toml'),
                                 '--redact=100', '--report-format=json',
                                 '--report-path=' + str((args.output / 'gitleaks.json').resolve())], check=False)
    evidence = {'tracked_files_checked': len(names), 'private_artifact_paths': forbidden,
                'secret_scan_exit_code': result.returncode, 'scope': 'Current tracked tree; not full Git history or clinical-data discovery'}
    (args.output / 'repository_guard.json').write_text(json.dumps(evidence, indent=2) + '\n')
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
