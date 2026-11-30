"""Exercise the real scanner with disposable nonfunctional credentials."""

from pathlib import Path
import secrets
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]


class SecretScanTests(unittest.TestCase):
    def scan(self, line):
        with tempfile.TemporaryDirectory(prefix='cardio-scanner-test-') as directory:
            root = Path(directory)
            target = root / 'data/reports/original_snapshot.json'
            target.parent.mkdir(parents=True)
            target.write_text(line + '\n')
            report = root.parent / (root.name + '-report.json')
            try:
                result = subprocess.run([str(ROOT / '.ci-tools/gitleaks'), 'dir', str(root),
                    '--config=' + str(ROOT / '.gitleaks.toml'), '--no-banner', '--redact=100',
                    '--report-format=json', '--report-path=' + str(report)], capture_output=True)
                return result.returncode, report.read_text()
            finally:
                report.unlink(missing_ok=True)

    def test_known_manifest_hash_is_not_a_credential(self):
        status, _ = self.scan('  "docs/api.md": "' + secrets.token_hex(32) + '",')
        self.assertEqual(status, 0)

    def test_allowlist_does_not_hide_real_credential_shapes(self):
        # This generated token has no account or permissions and is never logged.
        token = secrets.token_urlsafe(32)
        status, report = self.scan('api_key = "' + token + '"')
        self.assertEqual(status, 1)
        self.assertNotIn(token, report)


if __name__ == '__main__':
    unittest.main()
