import json
from pathlib import Path
import sqlite3
import stat
from threading import Event
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.database.connection import Base
from app.database.models import PredictionRecord, PredictionReceipt
from app.idempotency import execute_once
from app.services.prediction_service import prediction_service
from scripts.history_backup import backup, restore
from tests.conftest import TestingSessionLocal

DATA = {'input_schema_version':'uci-heart-v1','age':36,'sex':0,'cp':1,'trestbps':115,
        'chol':175,'fbs':0,'restecg':0,'thalach':178,'exang':0,'oldpeak':0.,'slope':1,'ca':0,'thal':3}
KEY = {'Idempotency-Key':'synthetic-request-0001'}


@pytest.mark.parametrize('batch', [False, True])
def test_repeat_is_identical_without_inference_and_conflicts_rejected(operator_client, monkeypatch, batch):
    url = '/api/v1/predict' + ('/batch' if batch else '') + '?persist=true'
    payload = [DATA, DATA] if batch else DATA
    first = operator_client.post(url, json=payload, headers=KEY)
    assert first.status_code == 200
    monkeypatch.setattr(prediction_service.engine, 'predict_patient', lambda *_: pytest.fail('Replay must not infer'))
    repeated = operator_client.post(url, json=payload, headers=KEY)
    assert repeated.status_code == 200 and repeated.json() == first.json()
    changed = {**DATA, 'age':37}
    assert operator_client.post(url, json=[changed] if batch else changed, headers=KEY).status_code == 409
    assert operator_client.get('/api/v1/history').json()['total'] == (2 if batch else 1)


def test_replays_remain_authorized_and_deleted_results_are_not_retained(operator_client, client):
    first = operator_client.post('/api/v1/predict?persist=true', json=DATA, headers=KEY).json()
    assert client.post('/api/v1/predict?persist=true', json=DATA, headers=KEY).status_code == 401
    assert operator_client.delete('/api/v1/history/' + str(first['id'])).status_code == 200
    assert operator_client.post('/api/v1/predict?persist=true', json=DATA, headers=KEY).status_code == 410
    with TestingSessionLocal() as db:
        receipt = db.query(PredictionReceipt).one()
        assert receipt.response_json is None and receipt.record_ids is None and receipt.deleted
        assert db.query(PredictionRecord).count() == 0


def test_failed_batch_leaves_no_receipt_and_retry_is_safe(operator_client, monkeypatch):
    original = prediction_service.process_batch_predictions
    def broken(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError('Failure before receipt commit')
    monkeypatch.setattr(prediction_service, 'process_batch_predictions', broken)
    url = '/api/v1/predict/batch?persist=true'
    assert operator_client.post(url, json=[DATA, DATA], headers=KEY).status_code == 500
    with TestingSessionLocal() as db:
        assert db.query(PredictionReceipt).count() == db.query(PredictionRecord).count() == 0
    monkeypatch.setattr(prediction_service, 'process_batch_predictions', original)
    assert operator_client.post(url, json=[DATA, DATA], headers=KEY).status_code == 200


def test_nonpersisting_requests_create_no_receipts(client):
    assert client.post('/api/v1/predict', json=DATA, headers=KEY).status_code == 200
    with TestingSessionLocal() as db:
        assert db.query(PredictionReceipt).count() == 0


def test_concurrent_sqlite_writers_commit_one_receipt(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path/'source.sqlite3'), connect_args={'timeout':5})
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    entered, release, attempted = Event(), Event(), Event()
    executions = []
    @event.listens_for(engine, "before_cursor_execute")
    def observe_insert(connection, cursor, statement, parameters, context, executemany):
        if entered.is_set() and "INSERT INTO prediction_receipts" in statement:
            attempted.set()
    def call(block):
        with sessions() as db:
            def action():
                executions.append(block)
                if block:
                    entered.set()
                    assert release.wait(5)
                return {'id':123,'result':'synthetic'}
            return execute_once(db, 'concurrent-synthetic-key', 'single', DATA, action)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(call, True)
        assert entered.wait(5)
        second = pool.submit(call, False)
        try:
            assert attempted.wait(5)
        finally:
            release.set()
        assert first.result(timeout=10) == second.result(timeout=10)
    assert executions == [True]
    with sessions() as db:
        assert db.query(PredictionReceipt).count() == 1
    engine.dispose()


def test_backup_restore_preserves_receipts_permissions_and_checksums(tmp_path):
    source, copied, restored = [tmp_path/name for name in ['source.sqlite3','backup.sqlite3','restored.sqlite3']]
    engine = create_engine('sqlite:///' + str(source))
    with engine.connect() as connection:
        connection.exec_driver_sql('PRAGMA journal_mode=WAL')
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine)() as db:
        def saved():
            record = PredictionRecord(**{k:v for k,v in DATA.items() if k!='input_schema_version'},
                prediction=0, probability=0.25, risk_tier='Low Risk', model_version='multicenter-app-1')
            db.add(record)
            db.flush()
            return {'id':record.id}
        assert execute_once(db, 'durable-synthetic-key', 'single', DATA, saved) == {'id':1}
    assert Path(str(source)+'-wal').exists()
    assert backup(source, copied) == 1
    engine.dispose()
    assert restore(copied, restored) == 1
    for path in [copied, Path(str(copied)+'.manifest.json'), restored]:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    reopened = create_engine('sqlite:///' + str(restored))
    with sessionmaker(bind=reopened)() as db:
        assert execute_once(db, 'durable-synthetic-key', 'single', DATA, lambda: pytest.fail('Restored receipt must replay')) == {'id':1}
        assert db.query(PredictionRecord).count() == 1
        assert db.query(PredictionRecord).one().probability == 0.25
    reopened.dispose()
    with pytest.raises(FileExistsError): restore(copied, restored)
    copied.write_bytes(copied.read_bytes() + b'corrupted')
    with pytest.raises(ValueError, match='checksum'): restore(copied, tmp_path/'bad.sqlite3')
    assert not (tmp_path/'bad.sqlite3').exists()


def test_backup_rejects_missing_wrong_database_and_existing_destination(tmp_path):
    with pytest.raises(ValueError): backup(tmp_path/'missing', tmp_path/'copy.sqlite3')
    source, target = tmp_path/'wrong.sqlite3', tmp_path/'target.sqlite3'
    with sqlite3.connect(source) as db: db.execute('CREATE TABLE unrelated (id int)')
    with pytest.raises(ValueError): backup(source, target)
    assert not target.exists()
    target.write_text('preserve this file')
    with pytest.raises(FileExistsError): backup(source, target)
    assert target.read_text() == 'preserve this file'
