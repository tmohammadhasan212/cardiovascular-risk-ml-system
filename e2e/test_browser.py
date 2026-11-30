"""Real Chromium, real model, disposable synthetic history; no deployment URL."""

import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.request
import time

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / '.ci-output/browser'


class BrowserFlows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OUTPUT.mkdir(parents=True, exist_ok=True)
        cls.playwright = sync_playwright().start()
        try:
            cls.browser = cls.playwright.chromium.launch()
        except BaseException:
            cls.playwright.stop()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cardio-browser-')
        self.addCleanup(self.temp.cleanup)
        self.key = secrets.token_urlsafe(32)
        private = 'demo' not in self._testMethodName
        self.database = Path(self.temp.name) / 'history.sqlite3'
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        self.base = f'http://127.0.0.1:{port}'
        log = open(Path(self.temp.name) / 'server.log', 'w')
        self.addCleanup(log.close)
        env = {**os.environ, 'HISTORY_ENABLED': str(private).lower(),
               'HISTORY_API_KEY': self.key if private else '',
               'DATABASE_URL': 'sqlite:///' + str(self.database),
               'MPLCONFIGDIR': str(Path(self.temp.name) / 'mpl'),
               'CORS_ORIGINS': '[]', 'DEBUG': 'false',
               'MODEL_PATH': str(ROOT/'models/deployed/multicenter-app-1/model.joblib'),
               'METADATA_PATH': str(ROOT/'models/deployed/multicenter-app-1/metadata.json'),
               'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
        self.server = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'app.main:app',
            '--host', '127.0.0.1', '--port', str(port)], cwd=ROOT, env=env, stdout=log, stderr=log)
        self.addCleanup(self.stop_server)
        deadline = time.monotonic() + 60
        while True:
            try:
                with urllib.request.urlopen(self.base + '/health', timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            if self.server.poll() is not None or time.monotonic() > deadline:
                (OUTPUT / (self._testMethodName + '.log')).write_text(Path(self.temp.name, 'server.log').read_text().replace(self.key, '[REDACTED]'))
                self.fail('Isolated browser test server failed to become ready')
            time.sleep(.1)
        self.context = self.browser.new_context(viewport={'width':1280, 'height':900})
        self.addCleanup(self.context.close)
        self.page = self.context.new_page()
        self.page.set_default_timeout(15000)
        self.errors = []
        self.page.on('pageerror', lambda error: self.errors.append(str(error)))
        self.page.goto(self.base)
        expect(self.page.locator('#active-model-summary')).to_contain_text('AdaBoost')

    def stop_server(self):
        if self.server.poll() is None:
            self.server.terminate()
            try:
                self.server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.server.kill()
                self.server.wait(timeout=10)

    def tearDown(self):
        failed = any(test is self for test, _ in self._outcome.result.failures + self._outcome.result.errors)
        if failed or self.errors:
            self.page.screenshot(path=str(OUTPUT / (self._testMethodName + '.png')), full_page=True)
            log = Path(self.temp.name, 'server.log').read_text()
            (OUTPUT / (self._testMethodName + '.log')).write_text(log.replace(self.key, '[REDACTED]'))
        self.assertEqual(self.errors, [], 'Unexpected browser JavaScript error')

    def tab(self, name):
        self.page.locator(f'[data-tab="{name}-tab"]').click()

    def sample(self):
        self.tab('assessment')
        self.page.locator('#btn-load-low-risk').click()

    def classify(self):
        self.page.locator('#btn-submit-prediction').click()
        expect(self.page.locator('#prediction-result-card')).to_be_visible()
        expect(self.page.locator('#btn-submit-prediction')).to_be_enabled()

    def unlock(self):
        self.tab('history')
        self.page.locator('#history-access-key').fill(self.key)
        self.page.locator('#history-unlock').click()
        expect(self.page.locator('#history-private')).to_be_visible()

    def count(self, expected):
        self.tab('history')
        self.page.locator('#btn-refresh-history').click()
        expect(self.page.locator('#stat-total-count')).to_have_text(str(expected))

    def test_demo_desktop_real_model_and_explanations(self):
        self.sample()
        self.classify()
        expect(self.page.locator('#result-percentage')).to_have_text('21.6')
        expect(self.page.locator('#prediction-class')).to_contain_text('Disease absent')
        expect(self.page.locator('#explanation-context')).to_contain_text('Kernel SHAP')
        expect(self.page.locator('#shap-attributions-list .attribution-item')).to_have_count(13)
        self.tab('history')
        expect(self.page.locator('#history-status')).to_contain_text('disabled')
        self.assertFalse(self.database.exists())

    def test_private_explicit_save_export_lock_and_reload(self):
        self.tab('history')
        self.page.locator('#history-access-key').fill('incorrect-synthetic-key')
        self.page.locator('#history-unlock').click()
        expect(self.page.locator('#history-error')).to_be_visible()
        expect(self.page.locator('#history-private')).to_be_hidden()
        self.unlock()
        self.sample()
        expect(self.page.locator('#save-prediction')).not_to_be_checked()
        self.classify()
        self.count(0)  # Unlocking alone must not enable saving.
        self.sample()
        self.page.locator('#save-prediction').check()
        self.classify()
        self.count(1)
        with self.page.expect_download() as download:
            self.page.locator('#history-export').click()
        self.assertEqual(download.value.suggested_filename, 'heart_disease_classifications.csv')
        text = Path(download.value.path()).read_text()
        self.assertEqual(len(text.strip().splitlines()), 2)
        self.page.locator('#history-lock').click()
        expect(self.page.locator('#history-private')).to_be_hidden()
        expect(self.page.locator('#history-table-body tr')).to_have_count(0)
        self.sample()
        expect(self.page.locator('#save-prediction')).to_be_disabled()
        expect(self.page.locator('#save-prediction')).not_to_be_checked()
        self.page.reload()
        self.tab('history')
        expect(self.page.locator('#history-private')).to_be_hidden()
        expect(self.page.locator('#history-access-key')).to_have_value('')
        self.assertEqual(self.page.evaluate('({local:localStorage.length,session:sessionStorage.length})'), {'local':0,'session':0})

    def test_committed_response_loss_reuses_key_without_duplicate(self):
        self.unlock()
        self.sample()
        self.page.locator('#save-prediction').check()
        keys = []
        def lose_first_response(route):
            keys.append(route.request.headers['idempotency-key'])
            if len(keys) == 1:
                response = route.fetch()
                self.assertEqual(response.status, 200)  # Real server has committed.
                route.abort('connectionreset')
            else:
                route.continue_()
        self.page.route('**/api/v1/predict?persist=true', lose_first_response)
        self.page.locator('#btn-submit-prediction').click()
        expect(self.page.locator('#prediction-error')).to_be_visible()
        expect(self.page.locator('#prediction-error')).to_contain_text('Check history')
        expect(self.page.locator('#btn-submit-prediction')).to_be_enabled()
        self.classify()
        self.assertEqual(len(keys), 2)
        self.assertEqual(keys[0], keys[1])
        self.count(1)

    def test_demo_mobile_form_validation_and_retryable_error(self):
        self.page.set_viewport_size({'width':390,'height':844})
        self.sample()
        self.page.locator('#age').fill('')
        self.page.locator('#btn-submit-prediction').click()
        self.assertFalse(self.page.locator('#patient-form').evaluate('(form)=>form.checkValidity()'))
        expect(self.page.locator('#prediction-result-card')).to_be_hidden()
        self.page.locator('#btn-load-low-risk').click()
        self.page.route('**/api/v1/predict', lambda route: route.fulfill(status=503,
            content_type='application/json', body=json.dumps({'detail':'Prediction service is busy. Please retry later.'})))
        self.page.locator('#btn-submit-prediction').click()
        expect(self.page.locator('#prediction-error')).to_contain_text('busy')
        expect(self.page.locator('#btn-submit-prediction')).to_be_enabled()
        self.page.unroute('**/api/v1/predict')
        self.classify()
        self.assertTrue(self.page.evaluate('document.documentElement.scrollWidth <= innerWidth'))

    def test_mobile_private_controls_and_history_are_contained(self):
        self.page.set_viewport_size({'width':390,'height':844})
        self.unlock()
        self.sample()
        self.page.locator('#save-prediction').check()
        self.classify()
        self.count(1)
        self.assertTrue(self.page.evaluate('document.documentElement.scrollWidth <= innerWidth'))
        self.assertGreaterEqual(self.page.locator('#history-lock').bounding_box()['height'], 44)
        self.page.locator('#history-lock').click()
        expect(self.page.locator('#history-private')).to_be_hidden()


if __name__ == '__main__':
    unittest.main(verbosity=2)
