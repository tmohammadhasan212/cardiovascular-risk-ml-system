"""Explicit offline SQLite recovery tools; never overwrite an existing file."""

from contextlib import closing
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(source, destination):
    source, destination = Path(source).resolve(), Path(destination).absolute()
    if not source.is_file():
        raise ValueError('Source database does not exist')
    destination.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    # O_EXCL also refuses symlinks; source is opened read-only, never created.
    descriptor = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(descriptor)
    try:
        with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)) as incoming:
            with closing(sqlite3.connect(destination)) as outgoing:
                incoming.backup(outgoing)
                if outgoing.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
                    raise ValueError('Database integrity check failed')
                tables = {row[0] for row in outgoing.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if not {'prediction_records', 'model_versions'} <= tables:
                    raise ValueError('Not a history database')
                return outgoing.execute('SELECT count(*) FROM prediction_records').fetchone()[0]
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def backup(source, destination):
    manifest = Path(str(destination) + '.manifest.json')
    if manifest.exists():
        raise FileExistsError('Backup manifest already exists')
    count = snapshot(source, destination)
    try:
        descriptor = os.open(manifest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, 'w') as handle:
            json.dump({'format': 1, 'sha256': digest(destination), 'records': count}, handle)
            handle.write('\n')
    except BaseException:
        Path(destination).unlink(missing_ok=True)
        raise
    return count


def restore(source, destination):
    manifest = json.loads(Path(str(source) + '.manifest.json').read_text())
    if manifest.get('format') != 1 or manifest.get('sha256') != digest(source):
        raise ValueError('Backup checksum does not match its manifest')
    count = snapshot(source, destination)
    if count != manifest['records']:
        Path(destination).unlink()
        raise ValueError('Restored row count does not match manifest')
    return count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['backup', 'restore'])
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    count = globals()[args.action](args.source, args.destination)
    print(json.dumps({'status': 'passed', 'action': args.action, 'records': count}))
