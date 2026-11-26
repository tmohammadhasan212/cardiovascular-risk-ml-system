"""Derived-feature missingness, fold-fitted transforms and frozen ablation choices."""

import builtins
import io
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.config import settings
from src.features.engineering import ClinicalFeatureEngineer, ENGINEERED_FEATURES
from src.models import feature_engineering_review as study
from src.models.evaluation_integrity import recorded_folds, validate_cv
from src.models.missingness_study import source_partitions


@pytest.fixture
def sample():
    return pd.DataFrame([dict(age=60.,sex=1,cp=2,trestbps=140.,chol=240.,fbs=0,restecg=0,
                             thalach=160.,exang=1,oldpeak=-1.,slope=1,ca=0,thal=3)],index=['example'])


def small_specs(plan, extras, memory=None):
    specs=study.specs_for_variant(plan,extras,memory)
    return {name:(pipeline,{key:values[:1] for key,values in grid.items()})
            for name,(pipeline,grid) in specs.items() if name in ['Logistic Regression','Decision Tree']}


def test_formulas_subset_names_and_input_immutability(sample):
    before=sample.copy(deep=True)
    engineer=ClinicalFeatureEngineer()
    transformed=engineer.fit_transform(sample)
    assert transformed.hr_max_ratio.iloc[0]==1.
    assert transformed.bp_chol_product.iloc[0]==33.6
    assert transformed.exang_oldpeak_interaction.iloc[0]==-1.
    assert transformed.age_risk_flag.iloc[0]==1.
    pd.testing.assert_frame_equal(sample,before)
    assert engineer.get_feature_names_out().tolist()==transformed.columns.tolist()
    sub=ClinicalFeatureEngineer(engineered_features=('age_risk_flag',))
    assert sub.transform(sample).columns.tolist()==sample.columns.tolist()+['age_risk_flag']
    assert clone(sub).engineered_features==('age_risk_flag',)
    disabled=ClinicalFeatureEngineer(include_engineered=False)
    pd.testing.assert_frame_equal(disabled.fit_transform(sample),sample)
    assert disabled.get_feature_names_out().tolist()==sample.columns.tolist()


@pytest.mark.parametrize('parent,derived', [('age','age_risk_flag'),('age','hr_max_ratio'),
    ('thalach','hr_max_ratio'),('chol','bp_chol_product'),('trestbps','bp_chol_product'),
    ('exang','exang_oldpeak_interaction'),('oldpeak','exang_oldpeak_interaction')])
def test_unknown_parent_remains_unknown_until_fold_imputation(sample,parent,derived):
    sample[parent]=np.nan
    assert np.isnan(ClinicalFeatureEngineer().transform(sample)[derived].iloc[0])


@pytest.mark.parametrize('features',[('unknown',),('hr_max_ratio','hr_max_ratio')])
def test_invalid_subset_is_rejected(sample,features):
    with pytest.raises(ValueError):
        ClinicalFeatureEngineer(engineered_features=features).fit_transform(sample)


def test_invalid_infinite_duplicate_and_array_shape_inputs_fail(sample):
    with pytest.raises(ValueError):
        ClinicalFeatureEngineer().transform(sample.drop(columns=['age']))
    with pytest.raises(ValueError):
        ClinicalFeatureEngineer().transform(np.ones((1,12)))
    sample['chol']=np.inf
    with pytest.raises(ValueError):
        ClinicalFeatureEngineer().transform(sample)


def test_full_feature_variants_preserve_seven_family_four_config_budget():
    plan=study.load_protocol()
    assert len(plan['variants'])==6
    for variant,extras in plan['variants'].items():
        specs=study.specs_for_variant(plan,extras)
        assert len(specs)==7 and all(len(ParameterGrid(grid))==4 for _,grid in specs.values())
        assert len(extras)==(0 if variant=='raw' else 4 if variant=='all_engineered' else 3)
        for pipeline,_ in specs.values():
            assert ('engineer' in pipeline.named_steps)==bool(extras)


def test_variant_ties_prefer_raw_not_outer_results():
    def record(score):return {'selected_model':'model','model_comparison':{'model':{'cv_roc_auc_mean':score}}}
    selections={'raw':record(.8),'new':record(.8)}
    assert study.choose_variant(selections,['raw','new'])=='raw'
    selections['new']=record(.81)
    assert study.choose_variant(selections,['raw','new'])=='new'


@pytest.mark.parametrize('by_site',[False,True])
def test_nested_variant_paths_are_train_only_frozen_and_reloadable(tmp_path,monkeypatch,by_site):
    plan=study.load_protocol()
    train,holdout=source_partitions(plan)
    fit,val=study.evaluation_folds(train,by_site=by_site,n_splits=3,forbidden_ids=holdout.index)[0]
    source,validation=train.iloc[fit],train.iloc[val]
    directory=tmp_path/'models'
    fits=[]
    original_fit=Pipeline.fit
    original_eval=study.evaluate_pipeline
    def tracked_fit(self,X,y,**kwargs):
        if isinstance(X,pd.DataFrame):
            assert set(X.index)<=set(source.index) and not set(X.index)&set(validation.index)
            fits.append(set(X.index))
        return original_fit(self,X,y,**kwargs)
    def guarded_eval(model,frame):
        assert set(frame.index)==set(validation.index)
        assert (directory/'selection.json').exists() and (directory/'bundle.joblib').exists()
        return original_eval(model,frame)
    def guard(opener):
        def call(path,*a,**k):
            assert '/data/external/' not in str(path) and 'shared_features_external_v1' not in str(path)
            return opener(path,*a,**k)
        return call
    with monkeypatch.context() as patch,threadpool_limits(limits=1):
        patch.setattr(Pipeline,'fit',tracked_fit)
        patch.setattr(study,'evaluate_pipeline',guarded_eval)
        patch.setattr(builtins,'open',guard(builtins.open))
        patch.setattr(io,'open',guard(io.open))
        result=study.run_outer(source,validation,plan,directory,by_site=by_site,outer_number=1,
                               forbidden_ids=holdout.index,spec_factory=small_specs)
    decision=json.loads((directory/'selection.json').read_text())
    memberships=[]
    for variant,selection in decision['inner_selections'].items():
        memberships.append(selection['folds'])
        inner=recorded_folds(source,selection['folds'])
        validate_cv(source,inner,by_site=by_site,forbidden_ids=set(validation.index)|set(holdout.index))
        for inner_fit,_ in inner:
            assert set(source.iloc[inner_fit].index) in fits
    assert all(m==memberships[0] for m in memberships)
    assert decision['joint_selected_variant']==study.choose_variant(decision['inner_selections'],plan['variant_order'])
    with threadpool_limits(limits=1):
        restored=joblib.load(directory/'bundle.joblib')
        for track,models in restored.items():
            for variant,model in models.items():
                assert model.memory is None
                assert original_eval(model,validation)==result['evaluations'][f'{track}/{variant}']
                numeric=model.named_steps['preprocessor'].transformers[0][2]
                raw=source[settings.ALL_FEATURE_COLUMNS]
                engineered=model.named_steps['engineer'].transform(raw) if 'engineer' in model.named_steps else raw
                expected=engineered[numeric].median().fillna(0).to_numpy()
                imputer=model.named_steps['preprocessor'].named_transformers_['num'].named_steps['imputer']
                np.testing.assert_array_equal(imputer.statistics_,expected)


def test_outer_labels_do_not_change_inner_feature_choice(tmp_path):
    plan=study.load_protocol();train,holdout=source_partitions(plan)
    a,b=study.evaluation_folds(train,by_site=True,forbidden_ids=holdout.index)[0]
    source,validation=train.iloc[a],train.iloc[b]
    altered=validation.copy();altered.target=1-altered.target
    with threadpool_limits(limits=1):
        one=study.run_outer(source,validation,plan,tmp_path/'one',by_site=True,outer_number=1,spec_factory=small_specs)
        two=study.run_outer(source,altered,plan,tmp_path/'two',by_site=True,outer_number=1,spec_factory=small_specs)
    assert one['frozen_hashes']['selection.json']==two['frozen_hashes']['selection.json']
    assert one['joint_selected_variant']==two['joint_selected_variant']


def test_gate_rejects_one_design_or_accuracy_only_gain():
    plan=study.load_protocol();rows=[]
    for scheme in plan['outer_designs']:
        for stage,ba in [('selected/raw',.8),('joint_selected',.81)]:
            rows.append({'scheme':scheme,'stage':stage,'balanced_accuracy':ba,'roc_auc':.88,'log_loss':.4})
    frame=pd.DataFrame(rows)
    assert study.gate(frame,plan)['passed']
    frame.loc[(frame.scheme=='held_out_site')&(frame.stage=='joint_selected'),'balanced_accuracy']=.79
    assert not study.gate(frame,plan)['passed']
    with pytest.raises(ValueError):study.gate(frame[frame.scheme=='stratified_split'],plan)
