"""Nested comparison of information-availability tiers, with no screening claim."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from src.config import settings
from src.data.multicenter import model_xy
from src.data.preprocessing import build_preprocessor
from src.models.evaluation_integrity import recorded_folds, validate_cv
from src.models.evaluation_review import METRICS
from src.models.feature_engineering_review import save_json
from src.models.missingness_study import ROOT, digest, metrics
from src.models.review_inputs import load_plan, populations
from src.models.selection import candidate_specs, tune_candidates

NAME='diagnostic_feature_review_v1'
PROTOCOL=ROOT/f'experiments/{NAME}.json'
REPORTS=ROOT/f'data/reports/{NAME}'
ARTIFACTS=ROOT/f'models/{NAME}'


def tier_specs(plan,features,memory=None):
    numeric=[c for c in settings.NUMERICAL_FEATURES if c in features]
    categorical=[c for c in settings.CATEGORICAL_FEATURES if c in features]
    result={}
    for family,(pipeline,_) in candidate_specs().items():
        pipeline.set_params(preprocessor=build_preprocessor(numerical_features=numeric,categorical_features=categorical),memory=memory)
        result[family]=(pipeline,plan['model_grids'][family])
    return result


def evaluate(model,frame,features):
    X,y=model_xy(frame,features)
    p=model.predict_proba(X)[:,1];pred=model.predict(X).astype(int)
    return {'metrics':metrics(y,pred,p),'predictions':[
        {'record_id':str(rid),'site':str(site),'target':int(t),'prediction':int(d),'probability':float(s),
         'error_type':'correct' if t==d else 'FN' if t else 'FP'}
        for rid,site,t,d,s in zip(frame.index,frame.site,y,pred,p)]}


def run_outer(source,validation,plan,parent_directory,directory,*,by_site,forbidden_ids=(),spec_factory=tier_specs):
    parent_directory,directory=Path(parent_directory),Path(directory)
    raw_decision=json.loads((parent_directory/'selection.json').read_text())
    raw=raw_decision['inner_selections']['raw']
    inner=recorded_folds(source,raw['folds'])
    validate_cv(source,inner,by_site=by_site,forbidden_ids=set(validation.index)|set(forbidden_ids))
    if raw_decision['training_ids']!=source.index.tolist():raise ValueError('Parent model training population mismatch')
    bundle=joblib.load(parent_directory/'bundle.joblib')
    selected={'full_13':bundle['selected']['raw']};fixed={'full_13':bundle['fixed']['raw']}
    decisions={'full_13':raw}
    directory.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='cardio-input-tier-cache-') as cache:
        for tier,features in plan['feature_sets'].items():
            if tier=='full_13':continue
            models,decision=tune_candidates(source,inner,spec_factory(plan,features,cache),feature_columns=features)
            selected[tier]=models[decision['selected_model']].set_params(memory=None)
            fixed_model=clone(bundle['fixed']['raw'])
            fixed_model.set_params(preprocessor=spec_factory(plan,features,None)['AdaBoost'][0].named_steps['preprocessor'],memory=cache)
            fixed[tier]=fixed_model.fit(source[features],source.target).set_params(memory=None)
            decisions[tier]=decision
            print(f"  {tier}: {decision['selected_model']}",flush=True)
        decision={'protocol_sha256':digest(PROTOCOL),'training_ids':source.index.tolist(),
                  'selections':decisions,'feature_sets':plan['feature_sets'],
                  'parent_hashes':{name:digest(parent_directory/name) for name in ['selection.json','bundle.joblib']}}
        save_json(directory/'selection.json',decision)
        joblib.dump({'selected':selected,'fixed':fixed},directory/'bundle.joblib')
    hashes={name:digest(directory/name) for name in ['selection.json','bundle.joblib']}
    values={f'{track}/{tier}':evaluate(model,validation,plan['feature_sets'][tier])
            for track,models in [('selected',selected),('fixed',fixed)] for tier,model in models.items()}
    if any(digest(directory/name)!=value for name,value in hashes.items()):raise ValueError('Frozen tier artifacts changed')
    return {'training_ids':source.index.tolist(),'validation_ids':validation.index.tolist(),
            'families':{tier:d['selected_model'] for tier,d in decisions.items()},'frozen_hashes':hashes,'evaluations':values}


def build_tables(folds,plan):
    metric_rows,predictions,contrasts=[],[],[]
    for fold in folds:
        context={'scheme':fold['scheme'],'outer_fold':fold['outer_fold']}
        for stage,value in fold['evaluations'].items():
            score=value['metrics']
            metric_rows.append({**context,'stage':stage,**{m:score[m] for m in METRICS},**score['confusion_matrix']})
            predictions.extend({**context,'stage':stage,**p} for p in value['predictions'])
        for track in ['selected','fixed']:
            full=fold['evaluations'][f'{track}/full_13']['metrics']
            for tier in plan['feature_sets']:
                if tier=='full_13':continue
                other=fold['evaluations'][f'{track}/{tier}']['metrics']
                contrasts.append({**context,'track':track,'contrast':f'full_13_minus_{tier}',
                                  **{m:full[m]-other[m] for m in METRICS}})
    outer=pd.DataFrame(metric_rows)
    summary=outer.groupby(['scheme','stage'])[METRICS].mean().reset_index()
    return outer,pd.DataFrame(predictions),summary,pd.DataFrame(contrasts)


def gate(summary,plan):
    limits=plan['research_gate'];rows=[]
    if set(summary.scheme)!=set(plan['outer_designs']):raise ValueError('Both designs required')
    for scheme,group in summary.groupby('scheme',sort=True):
        group=group.set_index('stage');basic=group.loc['selected/basic_6'];full=group.loc['selected/full_13']
        deltas={m:float(basic[m]-full[m]) for m in ['balanced_accuracy','roc_auc','recall']}
        passed=(deltas['balanced_accuracy']>=-limits['maximum_balanced_accuracy_loss']
                and deltas['roc_auc']>=-limits['maximum_auc_loss'] and deltas['recall']>=-limits['maximum_recall_loss'])
        rows.append({'scheme':scheme,'basic_minus_full':deltas,'passed':bool(passed)})
    return {'passed':all(r['passed'] for r in rows),'designs':rows,'deployment_changed':False,'screening_validity_established':False}


def run_review(reports=REPORTS,artifacts=ARTIFACTS):
    plan=load_plan(NAME);train,holdout,parent=populations(plan)
    reports.mkdir(parents=True,exist_ok=True);artifacts.mkdir(parents=True,exist_ok=True)
    (reports/'frozen_protocol.json').write_bytes(PROTOCOL.read_bytes())
    folds=[]
    with threadpool_limits(limits=1):
        for fold in parent['folds']:
            scheme,number=fold['scheme'],fold['outer_fold']
            parent_directory=ROOT/f'models/feature_engineering_review_v1/{scheme}/fold_{number}'
            for name,expected in fold['frozen_hashes'].items():
                if digest(parent_directory/name)!=expected:raise ValueError('Parent tier reference changed')
            print(f'{scheme} fold {number}: three reduced tiers; full13 reused',flush=True)
            value=run_outer(train.loc[fold['training_ids']],train.loc[fold['validation_ids']],plan,parent_directory,
                            artifacts/scheme/f'fold_{number}',by_site=scheme=='held_out_site',forbidden_ids=holdout.index)
            value.update(scheme=scheme,outer_fold=number);folds.append(value)
    outer,predictions,summary,contrasts=build_tables(folds,plan)
    sd=outer.groupby(['scheme','stage'])[METRICS].std(ddof=0).reset_index()
    means=contrasts.groupby(['scheme','track','contrast'])[METRICS].mean().reset_index()
    missing=[]
    for site,group in train.groupby('site'):
        for tier,features in plan['feature_sets'].items():
            missing.append({'site':site,'tier':tier,'records':len(group),'inputs':len(features),
                            'complete_records':int(group[features].notna().all(axis=1).sum()),
                            'missing_entries':int(group[features].isna().sum().sum())})
    for name,frame in [('outer_metrics',outer),('predictions',predictions),('summary',summary),('fold_sd',sd),
                        ('paired_contrasts',contrasts),('contrast_summary',means),('input_availability',pd.DataFrame(missing))]:
        frame.to_csv(reports/f'{name}.csv',index=False)
    decision=gate(summary,plan);save_json(reports/'decision.json',decision)
    result={'protocol_sha256':digest(PROTOCOL),'training_ids':train.index.tolist(),'excluded_holdout_ids':holdout.index.tolist(),
            'folds':[{k:v for k,v in f.items() if k!='evaluations'} for f in folds],
            'decision':decision,'holdout_scored':False,'external_used':False,'deployment_changed':False,
            'source_hashes':{path:digest(ROOT/path) for path in ['src/models/diagnostic_feature_review.py','src/models/review_inputs.py']}}
    save_json(reports/'results.json',result)
    print(json.dumps(decision,indent=2),flush=True)
    return result


if __name__=='__main__':run_review()
