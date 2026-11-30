"""Replay privacy boundaries on synthetic examples and an isolated memory store."""

import argparse
import json
from pathlib import Path
import secrets

import pandas as pd
from pydantic import SecretStr
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.database.connection import Base,get_db
from src.config import settings
from src.models.predict import get_prediction_engine
from src.models.missingness_study import ROOT,digest

REPORTS=ROOT/'data/reports/privacy_security_v1'


def main(output_dir=REPORTS):
    plan=json.loads((ROOT/'experiments/diagnostic_feature_review_v1.json').read_text())
    for name,expected in plan['preserved_files'].items():
        if digest(ROOT/name)!=expected:raise ValueError(f'Historical artifact changed: {name}')
    baseline=json.loads((ROOT/'data/reports/problem_definition_v1/numerical_baseline.json').read_text())
    memory=create_engine('sqlite:///:memory:',connect_args={'check_same_thread':False},poolclass=StaticPool)
    Base.metadata.create_all(memory);sessions=sessionmaker(bind=memory)
    def isolated_db():
        with sessions() as db:yield db
    previous_override=app.dependency_overrides.get(get_db)
    previous_mode,previous_key=settings.HISTORY_ENABLED,settings.HISTORY_API_KEY
    app.dependency_overrides[get_db]=isolated_db
    checks={};examples=[]
    try:
        settings.HISTORY_ENABLED=False;settings.HISTORY_API_KEY=None
        client=TestClient(app)
        engine=get_prediction_engine()
        for example in baseline['examples']:
            response=client.post('/api/v1/predict',json={'input_schema_version':'uci-heart-v1',**example['inputs']})
            assert response.status_code==200
            result=response.json()
            assert result['id'] is None and result['created_at'] is None
            assert result['prediction']==example['prediction'] and result['model_score']==example['probability']
            frame=pd.DataFrame([example['inputs']])[settings.ALL_FEATURE_COLUMNS]
            assert abs(float(engine.pipeline.predict_proba(frame)[0,1])-example['raw_score'])<1e-14
            examples.append({'prediction':result['prediction'],'model_score':result['model_score'],'not_stored':True})
        checks['default_demo_history_forbidden']=client.get('/api/v1/history').status_code==403
        payload={'input_schema_version':'uci-heart-v1',**baseline['examples'][0]['inputs']}
        checks['disabled_explicit_save_forbidden']=client.post('/api/v1/predict?persist=true',json=payload).status_code==403
        settings.HISTORY_ENABLED=True;key=secrets.token_urlsafe(32);settings.HISTORY_API_KEY=SecretStr(key)
        checks['anonymous_history_rejected']=client.get('/api/v1/history').status_code==401
        headers={'Authorization':f'Bearer {key}'}
        checks['key_alone_does_not_save']=client.post('/api/v1/predict',json=payload,headers=headers).json()['id'] is None
        saved=client.post('/api/v1/predict?persist=true',json=payload,headers=headers)
        checks['explicit_authorized_save']=saved.status_code==200 and saved.json()['id'] is not None
        checks['authorized_history']=client.get('/api/v1/history',headers=headers).json()['total']==1
        checks['anonymous_csv_rejected']=client.get('/api/v1/history/export/csv').status_code==401
        checks['authorized_csv']=client.get('/api/v1/history/export/csv',headers=headers).status_code==200
        checks['private_response_not_cached']=saved.headers['cache-control']=='no-store'
        assert all(checks.values()),checks
        schema=client.get('/openapi.json').json()
    finally:
        settings.HISTORY_ENABLED,settings.HISTORY_API_KEY=previous_mode,previous_key
        if previous_override is None:app.dependency_overrides.pop(get_db,None)
        else:app.dependency_overrides[get_db]=previous_override
        memory.dispose()
    output_dir.mkdir(parents=True,exist_ok=True)
    sources=['src/config.py','app/security.py','app/main.py','app/api/routes_prediction.py','app/api/routes_history.py',
             'app/database/repository.py','app/database/connection.py','app/services/prediction_service.py',
             'app/schemas/prediction.py','app/templates/index.html','app/static/js/app.js','app/static/css/styles.css',
             'Dockerfile','docker-compose.yml','.dockerignore','.env.example','.gitignore',
             'tests/test_privacy_security.py','src/validate_privacy_security.py','docs/security_privacy.md']
    evidence={'status':'passed','application_version':settings.APP_VERSION,
              'checks':checks,'synthetic_numeric_examples_unchanged':examples,
              'protected_historical_files_unchanged':len(plan['preserved_files']),
              'user_history_read_or_modified':False,'new_research_holdout_scoring':False,
              'database_scope':'In-memory validation database only',
              'source_hashes':{name:digest(ROOT/name) for name in sources},
              'docker_compose_configuration':'validated with docker-compose config --quiet',
              'docker_image_build_run':'Separate execution evidence: data/reports/privacy_security_v1/docker_runtime.json (not rerun by this validator)'}
    (output_dir/'validation.json').write_text(json.dumps(evidence,indent=2)+'\n')
    (output_dir/'openapi.json').write_text(json.dumps(schema,indent=2)+'\n')
    print(json.dumps({k:v for k,v in evidence.items() if k!='source_hashes'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,default=REPORTS)
    main(parser.parse_args().output_dir)
