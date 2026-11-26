"""Independent numerical references, repeated-case pairing and no-refit guards."""
from copy import deepcopy
import builtins
import io
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import permutation_test,t
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,brier_score_loss,log_loss
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from src.models import statistical_review as review
from src.models.statistical_methods import case_weights,weighted_metrics,sign_flip,corrected_t,holm_adjust
from src.models.missingness_study import ROOT

@pytest.fixture(scope='module')
def inputs():
    p=review.load_protocol()
    parent=json.loads((ROOT/p['parent_results']).read_text())
    frame=pd.read_csv(ROOT/p['parent_predictions'])
    return p,parent,frame

@pytest.mark.parametrize('probability',[[.1,.5,.5,.9],[0.,.5,.5,1.],[.5,.5,.5,.5]])
def test_weighted_metrics_match_explicit_duplicate_case_sklearn_reference(probability):
    y=np.array([0,1,0,1]); pred=np.array([0,0,1,1]); p=np.array(probability)
    weights=np.array([[1,1,1,1],[2,1,1,3]])
    actual=weighted_metrics(y,pred,p,weights)
    for row,w in zip(actual,weights):
        idx=np.repeat(np.arange(4),w); yy,pp,ss=y[idx],pred[idx],p[idx]
        specificity=np.mean(pp[yy==0]==0)
        expected=[accuracy_score(yy,pp),balanced_accuracy_score(yy,pp),precision_score(yy,pp,zero_division=0),
                  recall_score(yy,pp),specificity,f1_score(yy,pp),roc_auc_score(yy,ss),brier_score_loss(yy,ss),log_loss(yy,ss,labels=[0,1])]
        np.testing.assert_allclose(row,expected,rtol=0,atol=1e-12)

def test_resampling_is_record_level_stratified_reproducible():
    sites=np.repeat(['a','b'],4); target=np.tile([0,0,1,1],2)
    counts=case_weights(sites,target,25,42)
    np.testing.assert_array_equal(counts,case_weights(sites,target,25,42))
    assert counts.shape==(25,8)
    for site in ['a','b']:
        for label in [0,1]:
            np.testing.assert_array_equal(counts[:,(sites==site)&(target==label)].sum(axis=1),np.full(25,2))

def test_invalid_class_losing_draw_is_rejected_not_dropped():
    with pytest.raises(ValueError,match='class'):
        weighted_metrics([0,1,0,1],[0,1,0,1],[.1,.9,.2,.8],[[0,1,0,1]])

def test_center_sign_flip_matches_scipy_exact_enumeration_and_resolution():
    delta=np.array([.1,.2,.3,.4])
    actual=sign_flip(delta)
    reference=permutation_test((delta,),np.mean,permutation_type='samples',n_resamples=np.inf,alternative='two-sided')
    assert actual['raw_p']==reference.pvalue==.125
    assert actual['units']==4 and actual['sign_patterns']==16
    assert sign_flip([0.,0.,0.,0.])['raw_p']==1.

def test_corrected_t_uses_overlap_variance_and_two_sided_reference():
    delta=np.array([.01,.02,0.,.04,.03]); ratios=np.full(5,.25)
    result=corrected_t(delta,ratios)
    se=np.sqrt((1/5+.25)*np.var(delta,ddof=1))
    assert result['corrected_se']==pytest.approx(se)
    assert result['corrected_se']>result['naive_se']
    assert result['raw_p']==pytest.approx(2*t.sf(abs(delta.mean()/se),4))
    assert result['ci_low']==pytest.approx(delta.mean()-t.ppf(.975,4)*se)

def test_degenerate_variance_does_not_fabricate_significance():
    result=corrected_t([.1]*5,[.25]*5)
    assert result['raw_p']==1 and result['ci_low'] is None and result['t_statistic'] is None
    with pytest.raises(ValueError): corrected_t([.1,.2],[0.,.25])

def test_holm_known_vector_and_input_validation():
    np.testing.assert_allclose(holm_adjust([.01,.04,.03]),[.03,.06,.06])
    np.testing.assert_array_equal(holm_adjust([1.,1.]),[1.,1.])
    with pytest.raises(ValueError): holm_adjust([np.nan,.1])

@pytest.mark.parametrize('defect',['missing_row','wrong_label','excluded_case','duplicate','probability','seed','error_label'])
def test_prediction_alignment_tampering_fails(inputs,defect):
    p,parent,frame=inputs; data=frame.copy()
    if defect=='missing_row': data=data.iloc[1:]
    elif defect=='wrong_label': data.loc[0,'target']=1-data.loc[0,'target']
    elif defect=='excluded_case': data.loc[0,'record_id']=parent['excluded_holdout_ids'][0]
    elif defect=='duplicate': data.iloc[-1]=data.iloc[0]
    elif defect=='probability': data.loc[0,'probability']=1.1
    elif defect=='seed': data.loc[0,'estimator_seed']=999
    elif defect=='error_label': data.loc[0,'error_type']='invalid'
    with pytest.raises(ValueError): review.validate_predictions(data,parent,p)

def test_real_saved_predictions_keep_repeats_together_without_models_or_external_reads(inputs,monkeypatch):
    p,parent,frame=inputs
    cases=review.validate_predictions(frame,parent,p)
    counts=case_weights(cases.site,cases.target,3,42)
    def forbidden(*args,**kwargs): pytest.fail('Statistics must not fit/read models')
    def guard(opener):
        def call(path,*args,**kwargs):
            name=str(path)
            assert '.joblib' not in name and '/data/external/' not in name and 'shared_features_external_v1' not in name
            return opener(path,*args,**kwargs)
        return call
    with monkeypatch.context() as patch:
        patch.setattr(Pipeline,'fit',forbidden);patch.setattr(GridSearchCV,'fit',forbidden);patch.setattr(joblib,'load',forbidden)
        patch.setattr(builtins,'open',guard(builtins.open));patch.setattr(io,'open',guard(io.open))
        draws,outer=review.metric_draws(frame,parent,p,cases,counts)
        tests,centers,nulls=review.pair_tests(outer,p)
    assert draws.shape==(2,8,9,4) and len(outer)==216
    assert len(tests)==84 and len(centers)==168 and len(nulls)==672
    assert {r['units'] for r in tests if r['scheme']=='held_out_site'}=={4}
    assert {r['units'] for r in tests if r['scheme']=='stratified_split'}=={15}
    assert all(r['holm_family_size']==84 and r['holm_p']>=r['raw_p'] for r in tests)
    assert all(r['raw_p']>=.125 and not r['holm_reject'] for r in tests if r['scheme']=='held_out_site')

def test_paired_bootstrap_identical_model_draws_have_exact_zero_effect(inputs):
    p,_,_=inputs
    base=np.linspace(.1,.9,12)
    draws=np.broadcast_to(base,(2,8,9,12)).copy()
    models,pairs=review.interval_tables(draws,p)
    assert len(models)==144 and len(pairs)==378
    assert all(row['effect_a_minus_b']==row['ci_low']==row['ci_high']==0 for row in pairs)
