"""Sparse demographic metrics and strictly restricted diagnostic-input models."""

import json
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score,f1_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.config import settings
from src.models import fairness_review as fair
from src.models import diagnostic_feature_review as study
from src.models.review_inputs import load_plan,populations
from src.models.evaluation_integrity import recorded_folds,validate_cv


def test_demographic_boundaries_and_missing_categories():
    data=pd.DataFrame({'site':['a']*5,'target':[0,1,0,1,0],'age':[49,50,59,60,np.nan],'sex':[0,1,0,1,np.nan]})
    demo=fair.demographics(data)
    assert demo.age_band.tolist()==['under_50','50_to_59','50_to_59','60_plus','missing']
    assert demo.sex_group.tolist()==['0','1','0','1','missing']
    cells={(d,g):mask for d,g,mask in fair.groups(demo)}
    assert ('sex_by_age','missing|missing') in cells and cells[('sex_by_age','missing|missing')].sum()==1
    assert cells[('sex_by_age','0|60_plus')].sum()==0
    for dimension in ['sex','age_band','sex_by_age','site_by_sex','site_by_age']:
        np.testing.assert_array_equal(np.sum([m for (d,_),m in cells.items() if d==dimension],axis=0),np.ones(5))


@pytest.mark.parametrize('labels,predicted', [([],[]),([0,0],[0,0]),([1,1],[0,0])])
def test_undefined_metric_denominators_are_missing_not_zero(labels,predicted):
    values=fair.metric_draws(labels,predicted,np.full(len(labels),.4),np.ones((2,len(labels))))
    assert np.isnan(values['roc_auc']).all() and np.isnan(values['balanced_accuracy']).all()
    if not labels:assert all(np.isnan(v).all() for v in values.values())
    if labels==[0,0]:assert np.isnan(values['recall']).all() and np.isnan(values['precision']).all() and np.isnan(values['f1']).all()
    if labels==[1,1]:assert np.isnan(values['specificity']).all() and np.all(values['recall']==0)


def test_weighted_group_metrics_match_explicit_case_duplication():
    y=np.array([0,0,1,1]);d=np.array([0,1,0,1]);p=np.array([.1,.6,.6,.9]);w=np.array([[1,1,1,1],[2,1,1,3]])
    values=fair.metric_draws(y,d,p,w)
    for i,weights in enumerate(w):
        rows=np.repeat(np.arange(4),weights)
        assert values['roc_auc'][i]==pytest.approx(roc_auc_score(y[rows],p[rows]))
        assert values['f1'][i]==pytest.approx(f1_score(y[rows],d[rows]))
        assert values['accuracy'][i]==pytest.approx(np.mean(y[rows]==d[rows]))


@pytest.mark.parametrize('scores',[[np.nan],[np.inf],[-.1],[1.1]])
def test_invalid_demographic_metric_scores_fail_closed(scores):
    with pytest.raises(ValueError):fair.metric_draws([0],[0],scores,np.ones((2,1)))


def test_shared_resampling_preserves_each_observed_finest_stratum():
    frame=pd.DataFrame({'site':['a']*8+['b']*8,'target':[0,1]*8,'age':[40,60]*8,'sex':[0,1,1,0]*4})
    demo=fair.demographics(frame)
    w=fair.resampling_weights(demo,50,42)
    np.testing.assert_array_equal(w,fair.resampling_weights(demo,50,42))
    for indices in demo.groupby(['site','target','sex_group','age_band']).indices.values():
        np.testing.assert_array_equal(w[:,indices].sum(axis=1),np.full(50,len(indices)))
    info=fair.interval(np.array([.5,.4,np.nan,.6]))
    assert info['defined_resamples']==2 and info['undefined_resamples']==1


def test_fairness_parent_population_tampering_is_rejected():
    plan=load_plan(fair.NAME);train,_,parent=populations(plan)
    raw=pd.read_csv(fair.ROOT/plan['parent_predictions'],float_precision='round_trip')
    expected=fair.validate_prediction_table(raw,train,parent,plan)
    altered=expected.copy();altered.loc[altered.index[0],'target']=1-int(altered.iloc[0].target)
    with pytest.raises(ValueError):fair.validate_prediction_table(altered,train,parent,plan)
    with pytest.raises(ValueError):fair.validate_prediction_table(expected.iloc[1:],train,parent,plan)


def tiny_specs(plan,features,memory=None):
    specs=study.tier_specs(plan,features,memory)
    return {name:(model,{k:v[:1] for k,v in grid.items()}) for name,(model,grid) in specs.items() if name in ['Logistic Regression','AdaBoost']}


def test_input_tiers_and_preprocessing_use_only_named_measurements():
    plan=load_plan(study.NAME)
    assert [len(v) for v in plan['feature_sets'].values()]==[6,7,11,13]
    assert not set(plan['feature_sets']['basic_6']) & {'restecg','thalach','exang','oldpeak','slope','ca','thal'}
    for tier,features in plan['feature_sets'].items():
        specs=study.tier_specs(plan,features)
        assert len(specs)==7
        for model,_ in specs.values():
            transformer=model.named_steps['preprocessor']
            selected=transformer.transformers[0][2]+transformer.transformers[1][2]
            assert set(selected)==set(features) and transformer.remainder=='drop'


@pytest.mark.parametrize('by_site',[False,True])
def test_reduced_tiers_fit_and_freeze_before_outer_scoring(tmp_path,monkeypatch,by_site):
    plan=load_plan(study.NAME);train,holdout,parent=populations(plan)
    fold=next(f for f in parent['folds'] if (f['scheme']=='held_out_site')==by_site)
    source,validation=train.loc[fold['training_ids']],train.loc[fold['validation_ids']]
    parent_dir=study.ROOT/f"models/feature_engineering_review_v1/{fold['scheme']}/fold_{fold['outer_fold']}"
    output=tmp_path/'models';original_fit=Pipeline.fit;original_eval=study.evaluate
    def guarded_fit(self,X,y,**kwargs):
        if isinstance(X,pd.DataFrame):assert set(X.index)<=set(source.index) and not set(X.index)&set(holdout.index)
        return original_fit(self,X,y,**kwargs)
    def guarded_eval(model,frame,features):
        assert (output/'selection.json').exists() and (output/'bundle.joblib').exists()
        assert not set(frame.index)&set(holdout.index)
        return original_eval(model,frame,features)
    with monkeypatch.context() as patch,threadpool_limits(limits=1):
        patch.setattr(Pipeline,'fit',guarded_fit);patch.setattr(study,'evaluate',guarded_eval)
        result=study.run_outer(source,validation,plan,parent_dir,output,by_site=by_site,
                               forbidden_ids=holdout.index,spec_factory=tiny_specs)
    decision=json.loads((output/'selection.json').read_text());saved=joblib.load(output/'bundle.joblib')
    memberships=[]
    with threadpool_limits(limits=1):
        for tier,selection in decision['selections'].items():
            memberships.append(selection['folds'])
            validate_cv(source,recorded_folds(source,selection['folds']),by_site=by_site,forbidden_ids=set(validation.index)|set(holdout.index))
            features=plan['feature_sets'][tier]
            for track in ['selected','fixed']:
                model=saved[track][tier]
                assert model.memory is None and model.named_steps['preprocessor'].feature_names_in_.tolist()==features
                assert original_eval(model,validation,features)==result['evaluations'][f'{track}/{tier}']
                altered=validation[settings.ALL_FEATURE_COLUMNS].copy()
                for name in set(settings.ALL_FEATURE_COLUMNS)-set(features):altered[name]=123456.
                np.testing.assert_array_equal(model.predict_proba(validation[features]),model.predict_proba(altered))
    assert all(m==memberships[0] for m in memberships)


def test_reduced_input_gate_is_not_an_accuracy_only_or_one_design_decision():
    plan=load_plan(study.NAME);rows=[]
    for scheme in plan['outer_designs']:
        for tier,auc in [('full_13',.85),('basic_6',.84)]:
            rows.append({'scheme':scheme,'stage':f'selected/{tier}','balanced_accuracy':.8,'roc_auc':auc,'recall':.8})
    frame=pd.DataFrame(rows);assert study.gate(frame,plan)['passed']
    frame.loc[frame.stage=='selected/basic_6','recall']=.75
    assert not study.gate(frame,plan)['passed']
    with pytest.raises(ValueError):study.gate(frame[frame.scheme=='held_out_site'],plan)
