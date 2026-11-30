import logging
import re
from threading import BoundedSemaphore

from app.main import app
import app.main as main
from app.database.connection import get_db
from app.observability import safe_rollback
import app.services.prediction_service as service


VALID_PATIENT = {"input_schema_version":"uci-heart-v1", "age":36,"sex":0,"cp":1,"trestbps":115,"chol":175,"fbs":0,"restecg":0,"thalach":178,"exang":0,"oldpeak":0.,"slope":1,"ca":0,"thal":3}


def test_missing_model_is_retryable_and_private(client, monkeypatch, caplog):
    def broken():
        raise ValueError('private-measurement-and-secret')
    monkeypatch.setattr(service, 'get_prediction_engine', broken)
    with caplog.at_level(logging.ERROR, logger='cardio.runtime'):
        response = client.post('/api/v1/predict', json=VALID_PATIENT)
    assert response.status_code == 503
    assert response.headers['Retry-After'] == '5'
    assert 'private-measurement-and-secret' not in response.text + caplog.text
    assert 'model_unavailable' in caplog.text


def test_busy_rejects_without_blocking_health_and_releases(client, monkeypatch):
    slots = BoundedSemaphore(1)
    monkeypatch.setattr(main, 'prediction_slots', slots)
    slots.acquire()
    try:
        response = client.post('/api/v1/predict', json=VALID_PATIENT)
        assert response.status_code == 503
        assert response.headers['Retry-After'] == '2'
        assert client.get('/health').status_code == 200
    finally:
        slots.release()
    assert client.post('/api/v1/predict', json=VALID_PATIENT).status_code == 200
    assert slots.acquire(blocking=False)
    slots.release()


def test_database_dependency_failure_is_sanitized_correlated_and_not_reraised(operator_client, caplog):
    original = app.dependency_overrides[get_db]
    def broken():
        raise RuntimeError('private-sql-parameters')
        yield
    app.dependency_overrides[get_db] = broken
    try:
        with caplog.at_level(logging.ERROR, logger='cardio.runtime'):
            response = operator_client.get('/api/v1/history')
        assert response.status_code == 500
        assert re.fullmatch('[a-f0-9]{32}', response.headers['X-Request-ID'])
        assert response.headers['Cache-Control'] == 'no-store'
        assert response.headers['X-Frame-Options'] == 'DENY'
        assert response.headers['X-Request-ID'] in caplog.text
        assert 'private-sql-parameters' not in caplog.text + response.text
    finally:
        app.dependency_overrides[get_db] = original


def test_failed_rollback_does_not_disclose_or_mask_original_failure(caplog):
    class Broken:
        def rollback(self):
            raise RuntimeError('sensitive-database-location')
    with caplog.at_level(logging.ERROR, logger='cardio.runtime'):
        safe_rollback(Broken())
    assert 'rollback_failed' in caplog.text
    assert 'sensitive-database-location' not in caplog.text
