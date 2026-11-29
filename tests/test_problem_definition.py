"""Target semantics, additive API compatibility and preserved model outputs."""
import csv
from io import StringIO
import json
from pathlib import Path
import numpy as np
import pytest
from sqlalchemy import create_engine,inspect
from sqlalchemy.orm import Session
from app.database.connection import Base
from app.database.models import PredictionRecord
from src.problem_definition import TASK_ID,LEGACY_TIERS,problem_definition,prediction_semantics,score_band
from src.models.predict import get_prediction_engine

BASELINE=Path('data/reports/problem_definition_v1/numerical_baseline.json')

@pytest.mark.parametrize('score,band',[(0.,'low'),(.34996,'low'),(.35,'middle'),(.64996,'middle'),(.65,'high'),(1.,'high')])
def test_display_bands_preserve_existing_raw_score_boundaries(score,band):
    assert score_band(score)==band
    result=prediction_semantics(0,round(score,4),LEGACY_TIERS[band])
    assert result['score_band']==band and result['prediction_horizon'] is None
    assert result['score_calibrated'] is False

@pytest.mark.parametrize('score',[float('nan'),float('inf'),-.1,1.1])
def test_invalid_score_is_rejected(score):
    with pytest.raises(ValueError): score_band(score)

def test_problem_contract_has_recorded_label_mapping_and_no_future_horizon(client):
    data=client.get('/api/v1/analytics/problem-definition').json()
    assert data==problem_definition()
    assert data['task_id']==TASK_ID
    assert data['target_mapping']=={'0':0,'1':1,'2':1,'3':1,'4':1}
    assert data['prediction_horizon'] is None and data['clinical_validity_established'] is False
    assert data['score_calibrated'] is False
    info=client.get('/api/v1/analytics/model-info').json()
    assert info['problem_definition']==data

def test_prediction_aliases_preserve_numeric_baseline_and_score_directions(operator_client):
    client=operator_client
    baseline=json.loads(BASELINE.read_text())
    engine=get_prediction_engine()
    for row in baseline['examples']:
        response=client.post('/api/v1/predict?persist=true',json={'input_schema_version':'uci-heart-v1',**row['inputs']})
        assert response.status_code==200
        r=response.json()
        assert r['prediction']==row['prediction']
        assert r['model_score']==r['probability']==row['probability']
        assert r['risk_tier']==row['risk_tier']
        assert r['score_band']==score_band(row['raw_score'])
        assert r['task_id']==TASK_ID and r['target_timeframe']=='recorded_assessment'
        assert r['score_calibrated'] is False and r['prediction_horizon'] is None
        assert r['explanation_score_units']=='model_output_0_to_1'
        for attr in r['feature_attributions']:
            expected='increases_score' if attr['attribution']>0 else 'decreases_score' if attr['attribution']<0 else 'neutral'
            assert attr['score_direction']==expected
        stored=client.get(f"/api/v1/history/{r['id']}").json()
        assert stored['model_score']==r['model_score'] and stored['score_band']==r['score_band']
        assert stored['prediction_label']==r['prediction_label']
        assert engine.metadata['model_version']=='multicenter-app-1'

def test_new_history_filter_and_csv_append_canonical_fields(operator_client):
    client=operator_client
    rows=json.loads(BASELINE.read_text())['examples']
    for row in rows[:2]:
        assert client.post('/api/v1/predict?persist=true',json={'input_schema_version':'uci-heart-v1',**row['inputs']}).status_code==200
    canonical=client.get('/api/v1/history?score_band=low').json()
    legacy=client.get('/api/v1/history?risk_tier=Low%20Risk').json()
    assert canonical==legacy and canonical['total']==1
    assert client.get('/api/v1/history?score_band=low&risk_tier=High%20Risk').status_code==422
    assert client.get('/api/v1/history?score_band=clinical-high-risk').status_code==422
    stats=client.get('/api/v1/history/stats').json()
    assert stats['low_score_count']==stats['low_risk_count']
    assert stats['high_score_count']==stats['high_risk_count']
    assert stats['mean_model_score']==stats['average_predicted_risk']
    response=client.get('/api/v1/history/export/csv')
    exported=list(csv.DictReader(StringIO(response.text)))
    assert len(exported)==2
    assert all(r['task_id']==TASK_ID and r['prediction_horizon']=='' for r in exported)
    assert all(float(r['model_score'])==float(r['probability']) for r in exported)
    assert 'heart_disease_classifications.csv' in response.headers['content-disposition']

def test_old_rows_are_not_rewritten_or_assigned_verified_task():
    engine=create_engine('sqlite:///:memory:')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        row=PredictionRecord(age=50,sex=1,cp=0,trestbps=120,chol=200,fbs=0,restecg=0,thalach=150,exang=0,
                             oldpeak=.1,slope=0,ca=0,thal=1,prediction=0,probability=.35,risk_tier='Low Risk',model_version='1.0.0')
        db.add(row);db.commit()
        r=row.to_dict()
        assert r['task_id'] is None and r['score_calibrated'] is None
        assert r['prediction_label']=='Unverified legacy class'
        assert r['score_band']=='low' and r['probability']==.35
        assert r['input_schema_version']=='legacy-unverified' and r['patient_data']['cp']==0
        db.refresh(row)
        assert row.risk_tier=='Low Risk' and row.model_version=='1.0.0'
    columns={c['name'] for c in inspect(engine).get_columns('prediction_records')}
    assert 'risk_tier' in columns and 'probability' in columns and 'model_score' not in columns
    assert prediction_semantics(1,.49,'Moderate Risk')['prediction_label']=='Disease present (model class)'

def test_openapi_marks_legacy_fields_and_corrects_task_claims(client):
    schema=client.get('/openapi.json').json()
    assert schema['info']['title']=='Explainable Heart Disease Classification'
    assert 'future-event prediction horizon' in schema['info']['description']
    properties=schema['components']['schemas']['PredictionResponseSchema']['properties']
    assert properties['probability']['deprecated'] and properties['risk_tier']['deprecated']
    assert 'model_score' in properties and 'task_id' in properties
    assert schema['components']['schemas']['FeatureAttributionSchema']['properties']['direction']['deprecated']
    assert 'cardiovascular risk prediction' not in json.dumps(schema).lower()

def test_dashboard_names_class_and_score_separately(client):
    html=client.get('/').text
    assert 'Explainable Heart Disease Classification' in html
    assert 'Classification Demo' in html and 'Classify Record' in html
    assert 'Model score / 100' in html and '<th>Predicted Class</th>' in html
    assert 'Cardiovascular Risk Prediction' not in html and '>Low Risk<' not in html


def test_unregistered_live_model_version_cannot_inherit_current_task(tmp_path):
    from src.config import settings
    from src.models.predict import PredictionEngine

    metadata = json.loads(settings.METADATA_PATH.read_text())
    metadata['model_version'] = 'unreviewed-release'
    metadata_path = tmp_path / 'metadata.json'
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='no registered disease-presence semantics'):
        PredictionEngine(model_path=settings.MODEL_PATH, metadata_path=metadata_path)
