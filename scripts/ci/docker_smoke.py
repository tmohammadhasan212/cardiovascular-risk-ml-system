"""Exercise the built image using synthetic inputs and disposable private storage."""

import argparse
import json
from pathlib import Path
import secrets
import subprocess
import time
import urllib.error
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[2]


def docker(*args):
    result = subprocess.run(['docker', *args], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError('Docker operation failed: ' + result.stderr.strip())
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', default='cardio-ci:local')
    parser.add_argument('--output', type=Path, default=ROOT / '.ci-output')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    name = 'cardio-ci-' + uuid.uuid4().hex[:12]
    volume = name + '-private'
    volume_created = False
    containers = []
    key = secrets.token_urlsafe(32)
    checks = {}
    report = {'status': 'failed', 'image': args.image, 'checks': checks,
              'scope': 'Synthetic profiles; disposable Docker named volume; no host history mounts'}
    baseline = json.loads((ROOT / 'data/reports/problem_definition_v1/numerical_baseline.json').read_text())

    def start(suffix, private=False):
        container = name + '-' + suffix
        containers.append(container)
        options = ['run', '-d', '--name', container, '-p', '127.0.0.1::8000',
                   '-e', 'HISTORY_ENABLED=' + str(private).lower()]
        if private:
            options += ['-e', 'HISTORY_API_KEY=' + key, '-e', 'DATABASE_URL=sqlite:////app/private/history.db',
                        '--mount', f'type=volume,source={volume},target=/app/private']
        docker(*options, args.image)
        address = json.loads(docker('inspect', '--format', '{{json .NetworkSettings.Ports}}', container))
        base = 'http://127.0.0.1:' + address['8000/tcp'][0]['HostPort']
        for _ in range(120):
            try:
                status, _, body = request(base, '/health')
                if status == 200:
                    health = json.loads(body)
                    assert health['model_loaded'] and health['database_connected'] is (True if private else None)
                    return container, base
            except (OSError, ValueError):
                pass
            if docker('inspect', '--format', '{{.State.Running}}', container) != 'true':
                raise RuntimeError('Container exited during startup')
            time.sleep(1)
        raise TimeoutError('Container did not become ready')

    def request(base, path, payload=None, authorization=None, idempotency=None):
        headers = {'Content-Type': 'application/json'}
        if idempotency:
            headers['Idempotency-Key'] = idempotency
        if authorization:
            headers['Authorization'] = 'Bearer ' + authorization
        body = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(base + path, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                return response.status, response.headers, response.read()
        except urllib.error.HTTPError as response:
            return response.code, response.headers, response.read()

    try:
        demo, base = start('demo')
        for number, example in enumerate(baseline['examples']):
            payload = {'input_schema_version': 'uci-heart-v1', **example['inputs']}
            status, headers, body = request(base, '/api/v1/predict', payload)
            result = json.loads(body)
            assert status == 200 and result['id'] is None and result['created_at'] is None
            assert result['prediction'] == example['prediction'] and result['model_score'] == example['probability']
            assert headers['Cache-Control'] == 'no-store'
            checks[f'demo_numeric_example_{number + 1}'] = True
        assert request(base, '/api/v1/history')[0] == 403
        assert request(base, '/api/v1/predict?persist=true', payload)[0] == 403
        assert request(base, '/')[0] == 200
        inside = json.loads(docker('exec', demo, 'python', '-c',
            'import os,json;from pathlib import Path;print(json.dumps(dict(uid=os.getuid(),'
            'database=Path("/app/cardio_risk.db").exists(),env=Path("/app/.env").exists(),'
            'cache_writable=os.access("/tmp/matplotlib",os.W_OK))))'))
        assert inside == {'uid': 10001, 'database': False, 'env': False, 'cache_writable': True}
        checks['demo_private_boundary_and_nonroot'] = True
        docker('stop', demo)

        docker('volume', 'create', volume)
        volume_created = True
        private, base = start('private', private=True)
        assert request(base, '/api/v1/history')[0] == 401
        assert request(base, '/api/v1/history', authorization='incorrect')[0] == 401
        assert request(base, '/api/v1/predict?persist=true', payload)[0] == 401
        assert key.encode() not in request(base, '/')[2]
        status, _, body = request(base, '/api/v1/predict', payload, key)
        assert status == 200 and json.loads(body)['id'] is None
        request_key = 'docker-synthetic-single-001'
        status, _, body = request(base, '/api/v1/predict?persist=true', payload, key, request_key)
        assert status == 200 and json.loads(body)['id'] is not None
        saved = json.loads(body)
        assert json.loads(request(base, '/api/v1/predict?persist=true', payload, key, request_key)[2]) == saved
        status, _, body = request(base, '/api/v1/predict/batch?persist=true', [payload, payload], key)
        assert status == 200 and len(json.loads(body)) == 2
        assert all(row['id'] is not None for row in json.loads(body))
        assert json.loads(request(base, '/api/v1/history', authorization=key)[2])['total'] == 3
        assert request(base, '/api/v1/history/export/csv')[0] == 401
        assert request(base, '/api/v1/history/export/csv', authorization=key)[0] == 200
        checks['operator_authorization_and_explicit_saves'] = True
        assert docker('exec', private, 'stat', '-c', '%a:%u', '/app/private') == '700:10001'
        docker('stop', private)
        reopened, base = start('reopened', private=True)
        assert json.loads(request(base, '/api/v1/history', authorization=key)[2])['total'] == 3
        assert json.loads(request(base, '/api/v1/predict?persist=true', payload, key, request_key)[2]) == saved
        checks['durable_idempotent_replay'] = True
        docker('exec', reopened, 'python', 'scripts/history_backup.py', 'backup',
               '--source', '/app/private/history.db', '--destination', '/app/private/snapshot.sqlite3')
        docker('exec', reopened, 'python', 'scripts/history_backup.py', 'restore',
               '--source', '/app/private/snapshot.sqlite3', '--destination', '/app/private/recovery.sqlite3')
        count = docker('exec', reopened, 'python', '-c',
            'import sqlite3; c=sqlite3.connect("file:/app/private/recovery.sqlite3?mode=ro",uri=True); '
            'assert c.execute("SELECT count(*) FROM prediction_receipts").fetchone()[0]==1; '
            'print(c.execute("SELECT count(*) FROM prediction_records").fetchone()[0])')
        assert count == '3'
        assert docker('exec', reopened, 'stat', '-c', '%a', '/app/private/recovery.sqlite3') == '600'
        checks['private_backup_and_restore'] = True
        checks['named_volume_permissions_and_persistence_across_recreation'] = True
        report['status'] = 'passed'
    finally:
        failures = []
        for container in containers:
            logs = subprocess.run(['docker', 'logs', container], capture_output=True, text=True)
            (args.output / (container + '.log')).write_text((logs.stdout + logs.stderr).replace(key, '[REDACTED]'))
            result = subprocess.run(['docker', 'rm', '-f', container], capture_output=True)
            if result.returncode:
                failures.append('container removal failed')
        if volume_created:
            result = subprocess.run(['docker', 'volume', 'rm', volume], capture_output=True)
            if result.returncode:
                failures.append('volume removal failed')
        report['cleanup_errors'] = failures
        (args.output / 'docker-smoke.json').write_text(json.dumps(report, indent=2) + '\n')
        if failures:
            raise RuntimeError('; '.join(failures))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
