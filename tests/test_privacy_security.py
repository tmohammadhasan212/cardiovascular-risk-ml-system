"""Private-history authorization, opt-in persistence, redaction and atomic writes."""

import json
import os
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
from pydantic import SecretStr,ValidationError
import pytest

from app.main import app
from app.database.connection import get_db
from app.database.repository import PredictionRepository
from app.services.prediction_service import prediction_service
from src.config import Settings,settings
from tests.conftest import TestingSessionLocal


@pytest.fixture
def payload():
    return {'input_schema_version':'uci-heart-v1', 'age':36,'sex':0,'cp':1,'trestbps':115,
            'chol':175,'fbs':0,'restecg':0,'thalach':178,'exang':0,'oldpeak':0.,'slope':1,'ca':0,'thal':3}


def count():
    with TestingSessionLocal() as db:return PredictionRepository.get_total_count(db)


def test_demo_and_authenticated_inference_do_not_save_implicitly(client,operator_client,payload,monkeypatch):
    # Operator configuration does not turn an ordinary inference request into a write.
    for http in [client,operator_client]:
        result=http.post('/api/v1/predict',json=payload)
        assert result.status_code==200 and result.json()['id'] is None and result.json()['created_at'] is None
        assert result.headers['cache-control']=='no-store'
    assert count()==0


@pytest.mark.parametrize('method,path',[('GET','/api/v1/history'),('GET','/api/v1/history/stats'),
    ('GET','/api/v1/history/999'),('GET','/api/v1/history/export/csv'),('DELETE','/api/v1/history/999')])
def test_history_rejects_unauthorized_access_before_database(client,operator_client,monkeypatch,method,path):
    def forbidden_db():raise AssertionError('Unauthorized access must not open a history session')
    monkeypatch.setitem(app.dependency_overrides,get_db,forbidden_db)
    for headers in [{},{'Authorization':'Bearer wrong-key'},{'Authorization':'Basic not-a-bearer'}]:
        response=client.request(method,path,headers=headers)
        assert response.status_code==401 and response.headers['www-authenticate']=='Bearer'
        assert response.headers['cache-control']=='no-store'


def test_disabled_history_and_explicit_save_fail_before_inference(client,payload,monkeypatch):
    monkeypatch.setattr(settings,'HISTORY_ENABLED',False)
    monkeypatch.setattr(prediction_service.engine,'predict_patient',lambda *_: (_ for _ in ()).throw(AssertionError('No inference for denied persistence')))
    assert client.get('/api/v1/history').status_code==403
    assert client.post('/api/v1/predict?persist=true',json=payload).status_code==403
    assert client.post('/api/v1/predict/batch?persist=true',json=[payload]).status_code==403
    assert count()==0


def test_explicit_authorized_persistence_and_no_query_key_access(operator_client,client,payload):
    created=operator_client.post('/api/v1/predict?persist=true',json=payload)
    assert created.status_code==200 and created.json()['id'] is not None and count()==1
    assert client.get('/api/v1/history?api_key=test-only-history-operator-fixture-key-000000').status_code==401
    assert client.get('/api/v1/history').status_code==401
    assert operator_client.get('/api/v1/history').json()['total']==1
    assert operator_client.get('/api/v1/history/export/csv').status_code==200
    assert operator_client.delete(f"/api/v1/history/{created.json()['id']}").status_code==200
    assert count()==0


def test_batch_write_rolls_back_all_rows_on_failure(operator_client,payload,monkeypatch):
    original=PredictionRepository.create_prediction;calls=[]
    def fail_second(*a,**kw):
        calls.append(kw['commit'])
        if len(calls)==2:raise RuntimeError('sensitive-private-marker')
        return original(*a,**kw)
    monkeypatch.setattr(PredictionRepository,'create_prediction',fail_second)
    result=operator_client.post('/api/v1/predict/batch?persist=true',json=[payload,payload])
    assert result.status_code==500 and 'sensitive-private-marker' not in result.text
    assert calls==[False,False] and count()==0


def test_batch_success_requires_explicit_opt_in(operator_client,payload):
    result=operator_client.post('/api/v1/predict/batch',json=[payload,payload])
    assert result.status_code==200 and all(r['id'] is None for r in result.json()) and count()==0
    result=operator_client.post('/api/v1/predict/batch?persist=true',json=[payload,payload])
    assert result.status_code==200 and len({r['id'] for r in result.json()})==2 and count()==2


def test_bad_input_and_batch_bounds_do_not_echo_measurements(client,payload):
    invalid={**payload,'chol':-9876543,'unexpected':'sensitive-value-marker'}
    result=client.post('/api/v1/predict',json=invalid)
    assert result.status_code==422 and 'sensitive-value-marker' not in result.text and '-9876543' not in result.text
    assert all('input' not in error and 'ctx' not in error for error in result.json()['detail'])
    assert client.post('/api/v1/predict/batch',json=[]).status_code==422
    assert client.post('/api/v1/predict/batch',json=[payload]*(settings.MAX_BATCH_SIZE+1)).status_code==422


def test_internal_errors_are_generic_for_prediction_and_history(client,operator_client,payload,monkeypatch):
    monkeypatch.setattr(prediction_service.engine,'predict_patient',lambda *_: (_ for _ in ()).throw(ValueError('sensitive-value-marker')))
    result=client.post('/api/v1/predict',json=payload)
    assert result.status_code==500 and 'sensitive-value-marker' not in result.text
    monkeypatch.setattr(PredictionRepository,'get_history',lambda **_: (_ for _ in ()).throw(RuntimeError('database-private-marker')))
    http=TestClient(app,headers=operator_client.headers,raise_server_exceptions=False)
    result=http.get('/api/v1/history')
    assert result.status_code==500 and 'database-private-marker' not in result.text
    assert result.headers['cache-control']=='no-store'


def test_security_configuration_fails_closed_without_printing_key():
    with pytest.raises(ValidationError):Settings(_env_file=None,HISTORY_ENABLED=True,HISTORY_API_KEY=None)
    with pytest.raises(ValidationError) as info:Settings(_env_file=None,HISTORY_ENABLED=True,HISTORY_API_KEY='short-secret-marker')
    assert 'short-secret-marker' not in str(info.value)
    with pytest.raises(ValidationError):Settings(_env_file=None,CORS_ORIGINS=['*'])
    configured=Settings(_env_file=None,HISTORY_ENABLED=True,HISTORY_API_KEY='a'*40)
    assert 'a'*40 not in repr(configured)
    assert Settings(_env_file=None,HISTORY_ENABLED=False).HISTORY_ENABLED is False


def test_default_browser_privacy_and_cors_headers(client):
    result=client.get('/')
    assert result.headers['cache-control']=='no-store' and result.headers['x-frame-options']=='DENY'
    assert "script-src 'self'" in result.headers['content-security-policy']
    assert 'Demo mode:' in result.text and 'history-access-key' not in result.text
    result=client.options('/api/v1/history',headers={'Origin':'https://untrusted.example','Access-Control-Request-Method':'GET','Access-Control-Request-Headers':'authorization'})
    assert result.status_code==400 and 'access-control-allow-origin' not in result.headers


def test_readiness_reports_database_failure_in_private_mode(operator_client,monkeypatch):
    class Broken:
        def execute(self,*_):raise RuntimeError('private-database-details')
        def rollback(self):pass
    monkeypatch.setitem(app.dependency_overrides,get_db,lambda:Broken())
    response=operator_client.get('/health')
    assert response.status_code==503 and response.json()['database_connected'] is False
    assert 'private-database-details' not in response.text


def test_demo_startup_and_inference_do_not_create_a_database_file(tmp_path,payload):
    database=tmp_path/'demo.db'
    script='''
from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app
import json,os
with TestClient(app) as client:
    assert client.get('/health').json()['database_connected'] is None
    result=client.post('/api/v1/predict',json=json.loads(os.environ['PRIVACY_TEST_PAYLOAD']))
    assert result.status_code==200 and result.json()['id'] is None
assert not Path(os.environ['PRIVACY_TEST_DATABASE']).exists()
'''
    env={**os.environ,'DATABASE_URL':f'sqlite:///{database}','HISTORY_ENABLED':'false','HISTORY_API_KEY':'',
         'PRIVACY_TEST_PAYLOAD':json.dumps(payload),'PRIVACY_TEST_DATABASE':str(database)}
    process=subprocess.run([sys.executable,'-c',script],env=env,capture_output=True,text=True,timeout=60)
    assert process.returncode==0,process.stderr
    assert not database.exists()


def test_openapi_distinguishes_public_inference_from_required_history_auth(client):
    schema=client.get('/openapi.json').json()
    assert schema['paths']['/api/v1/predict']['post']['security']==[{}, {'HistoryOperator':[]}]
    assert schema['paths']['/api/v1/history']['get']['security']==[{'HistoryOperator':[]}]
    params=schema['paths']['/api/v1/predict']['post']['parameters']
    assert next(p for p in params if p['name']=='persist')['schema']['default'] is False
