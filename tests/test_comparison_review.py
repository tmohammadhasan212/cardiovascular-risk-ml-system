"""Fixed-budget equality, all-family exposure, source-only reconstruction and controls."""
import builtins
from copy import deepcopy
import io
import json
import joblib
import pytest
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from src.models import comparison_review as review
from src.models.missingness_study import ROOT, source_partitions

@pytest.fixture
def case():
    p=review.load_protocol()
    train,holdout=source_partitions(p)
    f=json.loads((ROOT/p['parent_results']).read_text())['folds'][0]
    directory=ROOT/'models/evaluation_review_v1'/f['scheme']/f"seed_{f['repeat_seed']}"/f"fold_{f['outer_fold']}"
    d=json.loads((directory/'selection.json').read_text())
    return p,train.loc[f['training_ids']],train.loc[f['validation_ids']],holdout,f,d

def test_declared_budget_and_identical_membership_fingerprints(case):
    p,source,_,_,_,d=case
    audit=review.audit_inner_choices(source,d,p)
    assert len(audit)==7 and {r['configurations'] for r in audit}=={4}
    assert {r['recorded_external_cv_fits'] for r in audit}=={12}
    assert {r['recorded_search_refits'] for r in audit}=={1}
    assert len({r['inner_membership_sha256'] for r in audit})==1
    assert {r['family'] for r in audit}==set(p['model_grids'])

@pytest.mark.parametrize('defect',['missing_family','duplicate_config','wrong_budget','wrong_mean','wrong_best','wrong_winner','wrong_training_ids'])
def test_unfair_or_tampered_training_decisions_fail_closed(case,defect):
    p,source,_,_,_,decision=case
    p,d=deepcopy(p),deepcopy(decision)
    comparison=d['selection']['model_comparison']
    if defect=='missing_family': comparison.pop('AdaBoost')
    elif defect=='duplicate_config': comparison['AdaBoost']['configurations'][1]=comparison['AdaBoost']['configurations'][0]
    elif defect=='wrong_budget': p['model_grids']['AdaBoost']['classifier__learning_rate']=p['model_grids']['AdaBoost']['classifier__learning_rate'][:3]
    elif defect=='wrong_mean': comparison['AdaBoost']['configurations'][0]['mean_roc_auc']+=.2
    elif defect=='wrong_best': comparison['AdaBoost']['best_params']={'classifier__learning_rate':999.}
    elif defect=='wrong_winner': d['selection']['selected_model']='AdaBoost'
    elif defect=='wrong_training_ids': d['training_ids']=list(reversed(d['training_ids']))
    with pytest.raises(ValueError): review.audit_inner_choices(source,d,p)

def test_every_family_refits_same_rows_without_grid_search_or_external_reads(case,monkeypatch):
    p,source,validation,holdout,f,d=case
    fits=[]
    real_fit=Pipeline.fit
    def tracked(self,X,y,**kwargs):
        assert set(X.index)==set(source.index)
        assert not set(X.index)&(set(validation.index)|set(holdout.index))
        assert kwargs=={}
        fits.append(set(X.index))
        return real_fit(self,X,y,**kwargs)
    def guard(opener):
        def call(path,*args,**kwargs):
            assert '/data/external/' not in str(path) and 'shared_features_external_v1' not in str(path)
            return opener(path,*args,**kwargs)
        return call
    with monkeypatch.context() as patch,threadpool_limits(limits=1):
        patch.setattr(Pipeline,'fit',tracked)
        patch.setattr(GridSearchCV,'fit',lambda *a,**k: pytest.fail('No new tuning is permitted'))
        patch.setattr(builtins,'open',guard(builtins.open))
        patch.setattr(io,'open',guard(io.open))
        fitted,audit,diagnostics=review.reconstruct_source(source,d,p,f['estimator_seed'])
    assert len(fitted)==len(diagnostics)==len(fits)==8
    assert len({json.dumps(r['preprocessing'],sort_keys=True) for r in diagnostics})==1
    assert all(r['refit_seconds']>=0 for r in diagnostics)
    assert review.DUMMY in fitted and review.DUMMY not in {r['family'] for r in audit}
    assert fitted[review.DUMMY].named_steps['classifier'].strategy=='prior'

def test_different_preprocessing_is_rejected(case,monkeypatch):
    p,source,_,_,f,d=case
    factory=review.seeded_specs
    def altered(protocol,seed):
        specs=factory(protocol,seed)
        specs['Decision Tree'][0].set_params(preprocessor__num__scaler__with_mean=False)
        return specs
    monkeypatch.setattr(review,'seeded_specs',altered)
    with threadpool_limits(limits=1),pytest.raises(ValueError,match='preprocessing'):
        review.reconstruct_source(source,d,p,f['estimator_seed'])

def test_all_models_freeze_before_scoring_and_parent_controls_reproduce(case,tmp_path,monkeypatch):
    p,source,validation,_,f,d=case
    real_eval=review.evaluate_pipeline
    seen=[]
    def guarded(pipeline,frame):
        assert (tmp_path/'comparison.json').exists() and (tmp_path/'all_families.joblib').exists()
        frozen=json.loads((tmp_path/'comparison.json').read_text())
        assert len(frozen['best_params'])==7
        assert frame.index.tolist()==validation.index.tolist()
        seen.append(type(pipeline.named_steps['classifier']).__name__)
        with monkeypatch.context() as patch:
            patch.setattr(Pipeline,'fit',lambda *a,**k: pytest.fail('Scoring must not refit'))
            return real_eval(pipeline,frame)
    with monkeypatch.context() as patch,threadpool_limits(limits=1):
        patch.setattr(review,'evaluate_pipeline',guarded)
        values,frozen,sha,models_sha=review.run_partition(source,validation,f,d,p,tmp_path)
    assert len(seen)==len(values)==8
    assert frozen['selected_by_training_cv']==f['selected_family']
    # Frozen results were produced on another BLAS/CPU platform. Keep native
    # decisions/memberships exact and use the production replay tolerance only
    # for floating-point outputs (observed x86/arm drift is about 1e-14).
    for family,stage in [(f['selected_family'],'selected'),(review.DUMMY,'dummy')]:
        actual,expected=values[family],f['evaluations'][stage]
        review.check_close(actual,expected)
        assert [{k:v for k,v in row.items() if k!='probability'} for row in actual['predictions']]==[
            {k:v for k,v in row.items() if k!='probability'} for row in expected['predictions']]
        assert actual['metrics']['confusion_matrix']==expected['metrics']['confusion_matrix']
    assert review.digest(tmp_path/'comparison.json')==sha and review.digest(tmp_path/'all_families.joblib')==models_sha
    restored=joblib.load(tmp_path/'all_families.joblib')
    with threadpool_limits(limits=1):
        assert all(real_eval(restored[k],validation)==v for k,v in values.items())

def test_endpoint_flags_are_ordered_grid_diagnostics_not_new_choices(case):
    p,source,_,_,_,d=case
    rows=review.audit_inner_choices(source,d,p)
    for row in rows:
        grid=json.loads(row['grid_values_json'])
        value=json.loads(row['selected_value_json'])
        assert value==grid[row['selected_grid_position']]
        assert row['endpoint_hit']==(row['selected_grid_position'] in [0,len(grid)-1])
        assert row['near_best_ties_1e12']>=1
    assert any(None in json.loads(r['grid_values_json']) for r in rows)
