"""Check that the repository gate distinguishes private files from research data."""

import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('guard', Path(__file__).resolve().parents[1] / 'repository_guard.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class RepositoryGuardTests(unittest.TestCase):
    def test_private_paths(self):
        for name in ['.env', '.env.production', 'sub/.env.local', 'cardio_risk.db',
                     'sub/history.sqlite3-wal', 'private/history.csv', 'exports/patients.csv',
                     'heart_disease_classifications.csv']:
            with self.subTest(path=name):
                self.assertTrue(guard.private_path(name))

    def test_public_research_paths(self):
        for name in ['.env.example', 'data/processed/heart_disease_multicenter.csv',
                     'data/reports/fairness_review_v1/group_metrics.csv', 'app/database/models.py',
                     'docs/security_privacy.md']:
            with self.subTest(path=name):
                self.assertFalse(guard.private_path(name))


if __name__ == '__main__':
    unittest.main()
