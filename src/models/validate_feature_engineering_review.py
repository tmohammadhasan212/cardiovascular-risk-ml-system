"""Verify feature ablations, nested choices and replay saved source-only models."""

import json
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from src.config import settings
from src.models import feature_engineering_review as study
from src.models.evaluation_integrity import recorded_folds, validate_cv
from src.models.missingness_study import ROOT, digest, source_partitions
from src.models.selection import rank_candidates


def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip')


def same(actual, expected):
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True),
                                  check_exact=False, check_dtype=False, atol=1e-12, rtol=0)


def validate(reports=study.REPORTS, artifacts=study.ARTIFACTS):
    plan=study.load_protocol()
    train,holdout=source_partitions(plan)
    result=json.loads((reports/'results.json').read_text())
    assert result['protocol_sha256']==digest(study.PROTOCOL)==digest(reports/'frozen_protocol.json')
    for path,expected in result['source_hashes'].items():assert digest(ROOT/path)==expected
    assert not any(result[key] for key in ['holdout_scored','external_used','deployment_changed'])
    assert result['training_ids']==train.index.tolist() and result['forbidden_holdout_ids']==holdout.index.tolist()
    assert len(result['folds'])==9
    reference=joblib.load(ROOT/plan['active_model'])
    folds=[]; inner_count=0; grid_count=0; refits=[]
    with threadpool_limits(limits=1):
        for fold in result['folds']:
            scheme,number=fold['scheme'],fold['outer_fold']
            by_site=scheme=='held_out_site'
            source,validation=train.loc[fold['training_ids']],train.loc[fold['validation_ids']]
            directory=artifacts/scheme/f'fold_{number}'
            for path,expected in fold['frozen_hashes'].items():assert digest(directory/path)==expected
            decision=json.loads((directory/'selection.json').read_text())
            assert decision['protocol_sha256']==digest(study.PROTOCOL)
            assert decision['training_ids']==source.index.tolist()
            assert set(decision['inner_selections'])==set(plan['variants'])
            first_memberships=None
            for variant,selection in decision['inner_selections'].items():
                inner=recorded_folds(source,selection['folds'])
                validate_cv(source,inner,by_site=by_site,forbidden_ids=set(validation.index)|set(holdout.index))
                inner_count+=len(inner)
                if first_memberships is None:first_memberships=selection['folds']
                assert first_memberships==selection['folds']
                specs=study.specs_for_variant(plan,plan['variants'][variant])
                assert set(selection['model_comparison'])==set(specs)
                for family,record in selection['model_comparison'].items():
                    expected_grid=list(ParameterGrid(plan['model_grids'][family]))
                    assert [row['params'] for row in record['configurations']]==expected_grid
                    for row in record['configurations']:
                        assert len(row['fold_roc_auc'])==len(inner)
                        np.testing.assert_allclose(np.mean(row['fold_roc_auc']),row['mean_roc_auc'],atol=1e-15,rtol=0)
                        grid_count+=1
                    winner=max(record['configurations'],key=lambda row:row['mean_roc_auc'])
                    assert record['best_params']==winner['params']
                    assert record['cv_roc_auc_mean']==winner['mean_roc_auc']
                assert selection['selected_model']==rank_candidates(selection['model_comparison'])[0]
                assert selection['ranking_by_training_cv']==rank_candidates(selection['model_comparison'])
            chosen=study.choose_variant(decision['inner_selections'],plan['variant_order'])
            assert chosen==decision['joint_selected_variant']==fold['joint_selected_variant']
            bundle=joblib.load(directory/'bundle.joblib')
            assert set(bundle)=={'selected','fixed'}
            evaluations={}
            X,y=source[settings.ALL_FEATURE_COLUMNS],source.target
            for track,models in bundle.items():
                assert set(models)==set(plan['variants'])
                for variant,model in models.items():
                    assert model.memory is None
                    extras=plan['variants'][variant]
                    assert ('engineer' in model.named_steps)==bool(extras)
                    engineered=model.named_steps['engineer'].transform(X) if extras else X
                    assert engineered.columns.tolist()==settings.ALL_FEATURE_COLUMNS+extras
                    pre=model.named_steps['preprocessor']
                    numeric=pre.transformers[0][2]
                    categorical=pre.transformers[1][2]
                    assert set(numeric+categorical)==set(settings.ALL_FEATURE_COLUMNS+extras)
                    stats=pre.named_transformers_['num'].named_steps['imputer'].statistics_
                    np.testing.assert_array_equal(stats,engineered[numeric].median().fillna(0).to_numpy())
                    expected=[]
                    for column in categorical:
                        mode=engineered[column].mode()
                        expected.append(mode.iloc[0] if len(mode) else 0)
                    np.testing.assert_array_equal(pre.named_transformers_['cat'].named_steps['imputer'].statistics_,expected)
                    if track=='fixed':
                        assert model.named_steps['classifier'].get_params()==reference.named_steps['classifier'].get_params()
                    else:
                        selection=decision['inner_selections'][variant]
                        family=selection['selected_model']
                        for key,value in selection['model_comparison'][family]['best_params'].items():
                            assert model.get_params()[key]==value
                        assert fold['selected_families'][variant]==family
                    stage=f'{track}/{variant}'
                    evaluations[stage]=study.evaluate_pipeline(model,validation)
                    # Preselected first-fold raw/full replays, not a new search.
                    if number==1 and stage in ['selected/raw','selected/all_engineered','fixed/all_engineered']:
                        repeated=clone(model).fit(X,y)
                        actual=study.evaluate_pipeline(repeated,validation)
                        same(pd.DataFrame(actual['predictions']),pd.DataFrame(evaluations[stage]['predictions']))
                        refits.append({'scheme':scheme,'stage':stage,'native_predictions_and_scores_reproduced':True})
            evaluations['joint_selected']=evaluations[f'selected/{chosen}']
            folds.append({**fold,'evaluations':evaluations})
        for scheme,design in plan['outer_designs'].items():
            group=[f for f in folds if f['scheme']==scheme]
            assert len(group)==design['folds']
            validate_cv(train,recorded_folds(train,group,'training_ids'),by_site=scheme=='held_out_site',forbidden_ids=holdout.index)
    outer,pred,summary,sd,contrasts=study.tables(folds,plan)
    for name,expected in [('outer_metrics',outer),('predictions',pred),('summary',summary),('fold_sd',sd),('paired_contrasts',contrasts)]:
        same(read_csv(reports/f'{name}.csv'),expected)
    effects=contrasts.groupby(['scheme','track','contrast'])[study.METRICS].mean().reset_index()
    same(read_csv(reports/'contrast_summary.csv'),effects)
    expected=pd.DataFrame([{'scheme':f['scheme'],'outer_fold':f['outer_fold'],'selected_variant':f['joint_selected_variant']} for f in folds])
    same(read_csv(reports/'variant_selection.csv'),expected)
    assert study.gate(summary,plan)==result['decision']==json.loads((reports/'decision.json').read_text())
    assert len(pred)==19084 and not set(pred.record_id)&set(holdout.index)
    for _,group in pred.groupby(['scheme','stage']):assert group.record_id.nunique()==len(group)==734
    # The fixed raw baseline must reproduce the already recorded same-split incumbent.
    prior=read_csv(ROOT/'data/reports/calibration_review_v1/predictions.csv')
    columns=['scheme','record_id','target','prediction','probability']
    baseline=prior[prior.stage=='raw_native'][columns].sort_values(['scheme','record_id'])
    current=pred[pred.stage=='fixed/raw'][columns].sort_values(['scheme','record_id'])
    same(current,baseline)
    evidence={'status':'passed','outer_folds':len(folds),'paired_feature_variants':6,'selected_and_fixed_pipelines_replayed':108,
              'variant_inner_membership_checks':inner_count,'grid_configurations_checked':grid_count,
              'source_prediction_rows_reproduced':len(pred),'representative_refits':refits,
              'fixed_raw_matches_previous_incumbent_same_split':True,
              'protected_historical_files_unchanged':len(plan['preserved_files']),
              'holdout_scored':False,'external_scored':False,'deployment_changed':False,
              'gate_passed':result['decision']['passed'],
              'source_hashes':{path:digest(ROOT/path) for path in ['src/features/engineering.py','src/models/feature_engineering_review.py',
                  'src/models/validate_feature_engineering_review.py','src/models/plot_feature_engineering_review.py','tests/test_feature_engineering_review.py']}}
    study.save_json(reports/'validation.json',evidence)
    print(json.dumps(evidence,indent=2))
    return evidence


if __name__=='__main__':
    validate()
