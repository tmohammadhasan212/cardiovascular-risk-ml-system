"""Reproduce subgroup uncertainty and reduced-input predictions/choices."""

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from src.config import settings
from src.models import fairness_review as fair, diagnostic_feature_review as diag
from src.models.review_inputs import load_plan,populations
from src.models.evaluation_integrity import recorded_folds,validate_cv
from src.models.feature_engineering_review import save_json
from src.models.missingness_study import ROOT,digest
from src.models.selection import rank_candidates


def read(path):return pd.read_csv(path,float_precision='round_trip')

def same(a,b):
    pd.testing.assert_frame_equal(a.reset_index(drop=True),b.reset_index(drop=True),check_dtype=False,
                                  check_exact=False,atol=1e-12,rtol=0)


def source_hashes():
    paths=['src/models/review_inputs.py','src/models/fairness_review.py','src/models/diagnostic_feature_review.py',
           'src/models/validate_fairness_diagnostic_reviews.py','src/models/plot_fairness_diagnostic_reviews.py',
           'tests/test_fairness_diagnostic_reviews.py']
    return {p:digest(ROOT/p) for p in paths}


def validate_fairness():
    plan=load_plan(fair.NAME);train,holdout,parent=populations(plan);reports=fair.REPORTS
    result=json.loads((reports/'results.json').read_text())
    assert result['protocol_sha256']==digest(fair.PROTOCOL)==digest(reports/'frozen_protocol.json')
    for name,value in result['source_hashes'].items():assert digest(ROOT/name)==value
    assert not any(result[k] for k in ['holdout_scored','external_used','model_changed','fairness_established'])
    subset=fair.validate_prediction_table(read(ROOT/plan['parent_predictions']),train,parent,plan)
    same(read(reports/'audited_predictions.csv'),subset)
    demo=fair.demographics(train);weights=fair.resampling_weights(demo,2000,20261129)
    assert digest(reports/'case_weights.npz')==result['weights_sha256']
    with np.load(reports/'case_weights.npz',allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['weights'],weights)
        assert saved['record_ids'].tolist()==train.index.tolist()
    for indices in demo.groupby(['site','target','sex_group','age_band']).indices.values():
        np.testing.assert_array_equal(weights[:,indices].sum(axis=1),np.full(2000,len(indices)))
    with threadpool_limits(limits=1):expected,gaps=fair.compute_tables(subset,train,plan,weights)
    table=read(reports/'group_metrics.csv');same(table,expected);same(read(reports/'disparities.csv'),gaps)
    assert len(table)==result['group_metric_rows'] and len(gaps)==result['disparity_rows']
    assert table[table.records==0].estimate.isna().all()
    assert table[(table.metric=='roc_auc')&((table.positives==0)|(table.negatives==0))].estimate.isna().all()
    assert (table.defined_resamples+table.undefined_resamples==2000).all()
    assert not set(subset.record_id)&set(holdout.index)
    evidence={'status':'passed','source_cases':734,'full_input_prediction_rows_reused':len(subset),
              'group_metric_rows_reproduced':len(table),'disparity_rows_reproduced':len(gaps),
              'shared_conditional_resamples_reproduced':2000,'empty_single_class_groups_are_explicit':True,
              'protected_historical_files_unchanged':len(plan['preserved_files']),
              'model_fitted':False,'holdout_scored':False,'external_scored':False,
              'fairness_established':False,'source_hashes':source_hashes()}
    save_json(reports/'validation.json',evidence)
    return evidence


def validate_diagnostic():
    plan=load_plan(diag.NAME);train,holdout,parent=populations(plan);reports=diag.REPORTS
    result=json.loads((reports/'results.json').read_text())
    assert result['protocol_sha256']==digest(diag.PROTOCOL)==digest(reports/'frozen_protocol.json')
    for name,value in result['source_hashes'].items():assert digest(ROOT/name)==value
    assert not any(result[k] for k in ['holdout_scored','external_used','deployment_changed'])
    assert result['training_ids']==train.index.tolist() and len(result['folds'])==9
    folds=[];grids=0;memberships=0;refits=[]
    with threadpool_limits(limits=1):
        for fold in result['folds']:
            scheme,number=fold['scheme'],fold['outer_fold'];by_site=scheme=='held_out_site'
            source,validation=train.loc[fold['training_ids']],train.loc[fold['validation_ids']]
            directory=diag.ARTIFACTS/scheme/f'fold_{number}'
            for name,value in fold['frozen_hashes'].items():assert digest(directory/name)==value
            decision=json.loads((directory/'selection.json').read_text())
            assert decision['training_ids']==source.index.tolist() and decision['feature_sets']==plan['feature_sets']
            parentdir=ROOT/f'models/feature_engineering_review_v1/{scheme}/fold_{number}'
            for name,value in decision['parent_hashes'].items():assert digest(parentdir/name)==value
            previous=json.loads((parentdir/'selection.json').read_text())['inner_selections']['raw']
            assert decision['selections']['full_13']==previous
            models=joblib.load(directory/'bundle.joblib');values={}
            reference=joblib.load(parentdir/'bundle.joblib')['fixed']['raw']
            for tier,features in plan['feature_sets'].items():
                selection=decision['selections'][tier]
                assert selection['folds']==previous['folds']
                inner=recorded_folds(source,selection['folds'])
                validate_cv(source,inner,by_site=by_site,forbidden_ids=set(validation.index)|set(holdout.index))
                memberships+=len(inner)
                assert set(selection['model_comparison'])==set(plan['model_grids'])
                for family,record in selection['model_comparison'].items():
                    assert [r['params'] for r in record['configurations']]==list(ParameterGrid(plan['model_grids'][family]))
                    for row in record['configurations']:
                        np.testing.assert_allclose(np.mean(row['fold_roc_auc']),row['mean_roc_auc'],atol=1e-15,rtol=0);grids+=1
                    winner=max(record['configurations'],key=lambda r:r['mean_roc_auc'])
                    assert record['best_params']==winner['params']
                assert selection['selected_model']==rank_candidates(selection['model_comparison'])[0]==fold['families'][tier]
                for track in ['selected','fixed']:
                    model=models[track][tier];pre=model.named_steps['preprocessor']
                    assert model.memory is None and pre.feature_names_in_.tolist()==features
                    numerical,categorical=pre.transformers[0][2],pre.transformers[1][2]
                    assert set(numerical+categorical)==set(features)
                    np.testing.assert_array_equal(pre.named_transformers_['num'].named_steps['imputer'].statistics_,source[numerical].median().fillna(0))
                    modes=[source[c].mode().iloc[0] if len(source[c].mode()) else 0 for c in categorical]
                    np.testing.assert_array_equal(pre.named_transformers_['cat'].named_steps['imputer'].statistics_,modes)
                    if track=='fixed':assert model.named_steps['classifier'].get_params()==reference.named_steps['classifier'].get_params()
                    else:
                        for key,value in selection['model_comparison'][selection['selected_model']]['best_params'].items():assert model.get_params()[key]==value
                    stage=f'{track}/{tier}';values[stage]=diag.evaluate(model,validation,features)
                    if number==1 and tier=='basic_6':
                        fitted=clone(model).fit(source[features],source.target)
                        same(pd.DataFrame(diag.evaluate(fitted,validation,features)['predictions']),pd.DataFrame(values[stage]['predictions']))
                        refits.append({'scheme':scheme,'stage':stage,'scores_reproduced':True})
            values={f'{track}/{tier}':values[f'{track}/{tier}'] for track in ['selected','fixed'] for tier in models[track]}
            folds.append({**fold,'evaluations':values})
        for scheme in plan['outer_designs']:
            selected=[f for f in folds if f['scheme']==scheme]
            validate_cv(train,recorded_folds(train,selected,'training_ids'),by_site=scheme=='held_out_site',forbidden_ids=holdout.index)
    outer,predictions,summary,contrasts=diag.build_tables(folds,plan)
    for name,frame in [('outer_metrics',outer),('predictions',predictions),('summary',summary),('paired_contrasts',contrasts)]:same(read(reports/f'{name}.csv'),frame)
    same(read(reports/'fold_sd.csv'),outer.groupby(['scheme','stage'])[diag.METRICS].std(ddof=0).reset_index())
    same(read(reports/'contrast_summary.csv'),contrasts.groupby(['scheme','track','contrast'])[diag.METRICS].mean().reset_index())
    assert diag.gate(summary,plan)==result['decision']==json.loads((reports/'decision.json').read_text())
    prior=read(ROOT/plan['parent_predictions']);cols=['scheme','record_id','target','prediction','probability']
    for track in ['selected','fixed']:
        same(predictions[predictions.stage==f'{track}/full_13'][cols].sort_values(['scheme','record_id']),
             prior[prior.stage==f'{track}/raw'][cols].sort_values(['scheme','record_id']))
    availability=[]
    for site,group in train.groupby('site'):
        for tier,features in plan['feature_sets'].items():
            availability.append({'site':site,'tier':tier,'records':len(group),'inputs':len(features),
                                 'complete_records':int(group[features].notna().all(axis=1).sum()),
                                 'missing_entries':int(group[features].isna().sum().sum())})
    same(read(reports/'input_availability.csv'),pd.DataFrame(availability))
    assert len(predictions)==11744 and not set(predictions.record_id)&set(holdout.index)
    for _,group in predictions.groupby(['scheme','stage']):assert group.record_id.nunique()==len(group)==734
    evidence={'status':'passed','outer_evaluations':9,'input_tiers':4,'saved_pipelines_replayed':72,
              'new_reduced_input_pipelines':54,'full_input_pipelines_reused':18,'grid_records_checked':grids,
              'tier_inner_fold_memberships_checked':memberships,'prediction_rows_reproduced':len(predictions),
              'representative_refits':refits,'full13_matches_frozen_parent':True,
              'protected_historical_files_unchanged':len(plan['preserved_files']),
              'holdout_scored':False,'external_scored':False,'deployment_changed':False,
              'reduced_input_gate_passed':result['decision']['passed'],'screening_validity_established':False,'source_hashes':source_hashes()}
    save_json(reports/'validation.json',evidence)
    return evidence


if __name__=='__main__':
    print(json.dumps({'fairness':validate_fairness(),'diagnostic_inputs':validate_diagnostic()},indent=2))
