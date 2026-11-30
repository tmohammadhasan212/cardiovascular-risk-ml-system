"""Descriptive demographic disparities with conditional fixed-prediction intervals."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.models.statistical_methods import weighted_metrics
from src.models.review_inputs import load_plan,populations
from src.models.missingness_study import ROOT,digest
from src.models.feature_engineering_review import save_json

NAME='fairness_review_v1';PROTOCOL=ROOT/f'experiments/{NAME}.json';REPORTS=ROOT/f'data/reports/{NAME}'
METRICS=['accuracy','balanced_accuracy','precision','recall','specificity','f1','roc_auc','brier_score',
         'selection_rate','false_positive_rate','false_negative_rate']


def demographics(frame):
    result=frame[['site','target','age','sex']].copy()
    if not result.sex.dropna().isin([0,1]).all() or np.isinf(result.age).any():raise ValueError('Invalid demographic values')
    result['sex_group']=result.sex.map({0:'0',1:'1'}).fillna('missing')
    result['age_band']=np.select([result.age<50,(result.age>=50)&(result.age<60),result.age>=60],
                                  ['under_50','50_to_59','60_plus'],default='missing')
    return result


def groups(demo):
    output=[('overall','all',np.ones(len(demo),dtype=bool))]
    sexes=['0','1','missing'];ages=['under_50','50_to_59','60_plus','missing']
    output.extend(('sex',s,(demo.sex_group==s).to_numpy()) for s in sexes)
    output.extend(('age_band',a,(demo.age_band==a).to_numpy()) for a in ages)
    output.extend(('sex_by_age',f'{s}|{a}',((demo.sex_group==s)&(demo.age_band==a)).to_numpy()) for s in sexes for a in ages)
    for site in sorted(demo.site.unique()):
        output.extend(('site_by_sex',f'{site}|{s}',((demo.site==site)&(demo.sex_group==s)).to_numpy()) for s in sexes)
        output.extend(('site_by_age',f'{site}|{a}',((demo.site==site)&(demo.age_band==a)).to_numpy()) for a in ages)
    return output


def resampling_weights(demo,resamples,seed):
    rng=np.random.default_rng(seed);weights=np.zeros((resamples,len(demo)),dtype=np.int16)
    strata=demo.groupby(['site','target','sex_group','age_band'],sort=True).indices
    for indices in strata.values():
        n=len(indices);weights[:,indices]=rng.multinomial(n,np.full(n,1/n),size=resamples)
    return weights


def divide(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)


def metric_draws(y,pred,p,weights):
    y,pred,p=np.asarray(y),np.asarray(pred),np.asarray(p,dtype=float)
    w=np.asarray(weights,dtype=float)
    if w.ndim!=2 or w.shape[1]!=len(y) or pred.shape!=y.shape or p.shape!=y.shape:
        raise ValueError('Aligned predictions and case weights required')
    if not np.isin(y,[0,1]).all() or not np.isin(pred,[0,1]).all() or not np.isfinite(p).all() or ((p<0)|(p>1)).any() or not np.isfinite(w).all() or (w<0).any():
        raise ValueError('Invalid predictions, scores or case weights')
    n=w.sum(axis=1);pos=w@(y==1);neg=w@(y==0)
    tp=w@((y==1)&(pred==1));tn=w@((y==0)&(pred==0));fp=neg-tn;fn=pos-tp
    recall,specificity=divide(tp,pos),divide(tn,neg)
    auc=np.full(len(w),np.nan)
    if set(y)=={0,1}:
        valid=(pos>0)&(neg>0)
        if valid.any():auc[valid]=weighted_metrics(y,pred,p,w[valid])[:,6]
    return dict(accuracy=divide(tp+tn,n),balanced_accuracy=(recall+specificity)/2,
                precision=divide(tp,tp+fp),recall=recall,specificity=specificity,
                f1=divide(2*tp,2*tp+fp+fn),roc_auc=auc,brier_score=divide(w@((y-p)**2),n),
                selection_rate=divide(tp+fp,n),false_positive_rate=divide(fp,neg),false_negative_rate=divide(fn,pos))


def interval(values):
    point=float(values[0]) if np.isfinite(values[0]) else None
    boot=values[1:];valid=boot[np.isfinite(boot)]
    low,high=np.quantile(valid,[.025,.975]) if len(valid) else (None,None)
    return {'estimate':point,'conditional_low':float(low) if low is not None else None,
            'conditional_high':float(high) if high is not None else None,'defined_resamples':len(valid),
            'undefined_resamples':len(boot)-len(valid),'point_defined':point is not None}


def validate_prediction_table(predictions,train,parent,plan):
    expected=set(train.index)
    subset=predictions[predictions.stage.isin(plan['stages'])].copy()
    if len(subset)!=len(train)*len(plan['stages'])*len(plan['schemes']):raise ValueError('Incomplete full-input prediction table')
    if subset.duplicated(['scheme','stage','record_id']).any():raise ValueError('Repeated source case per model/design')
    for (scheme,stage),group in subset.groupby(['scheme','stage']):
        if scheme not in plan['schemes'] or set(group.record_id)!=expected:raise ValueError('Unexpected population')
        actual=group.set_index('record_id').loc[train.index]
        if not np.array_equal(actual.target,train.target) or not np.array_equal(actual.site,train.site):raise ValueError('Case labels/sites mismatch')
        for fold in [f for f in parent['folds'] if f['scheme']==scheme]:
            if set(group[group.outer_fold==fold['outer_fold']].record_id)!=set(fold['validation_ids']):raise ValueError('Prediction fold mismatch')
    return subset


def compute_tables(subset,train,plan,weights):
    demo=demographics(train);all_weights=np.vstack([np.ones(len(train),dtype=np.int16),weights])
    rows,disparities=[],[]
    for (scheme,stage),sub in subset.groupby(['scheme','stage'],sort=True):
        ordered=sub.set_index('record_id').loc[train.index]
        draws={}
        for dimension,group,mask in groups(demo):
            y=ordered.target.to_numpy()[mask];pred=ordered.prediction.to_numpy()[mask];p=ordered.probability.to_numpy()[mask]
            scores=metric_draws(y,pred,p,all_weights[:,mask]);draws[(dimension,group)]=scores
            n=len(y);pos=int((y==1).sum());neg=int((y==0).sum())
            context={'scheme':scheme,'stage':stage,'dimension':dimension,'group':group,'records':n,
                     'positives':pos,'negatives':neg,'predicted_positives':int((pred==1).sum()),
                     'tn':int(((y==0)&(pred==0)).sum()),'fp':int(((y==0)&(pred==1)).sum()),
                     'fn':int(((y==1)&(pred==0)).sum()),'tp':int(((y==1)&(pred==1)).sum()),
                     'sparse_flag':n<30 or pos<10 or neg<10}
            rows.extend({**context,'metric':metric,**interval(scores[metric])} for metric in METRICS)
        for dimension,a,b in [('sex','1','0'),('age_band','50_to_59','under_50'),('age_band','60_plus','under_50')]:
            for metric in plan['disparity_metrics']:
                value=draws[(dimension,a)][metric]-draws[(dimension,b)][metric]
                disparities.append({'scheme':scheme,'stage':stage,'dimension':dimension,'contrast':f'{a}_minus_{b}',
                                    'metric':metric,**interval(value)})
        print(f'Computed demographic groups: {scheme}, {stage}',flush=True)
    return pd.DataFrame(rows),pd.DataFrame(disparities)


def run_review(reports=REPORTS):
    plan=load_plan(NAME);train,holdout,parent=populations(plan)
    predictions=pd.read_csv(ROOT/plan['parent_predictions'],float_precision='round_trip')
    subset=validate_prediction_table(predictions,train,parent,plan)
    reports.mkdir(parents=True,exist_ok=True)
    (reports/'frozen_protocol.json').write_bytes(PROTOCOL.read_bytes())
    demo=demographics(train);config=plan['uncertainty']
    weights=resampling_weights(demo,config['resamples'],config['seed'])
    with threadpool_limits(limits=1):table,gaps=compute_tables(subset,train,plan,weights)
    table.to_csv(reports/'group_metrics.csv',index=False);gaps.to_csv(reports/'disparities.csv',index=False)
    subset.to_csv(reports/'audited_predictions.csv',index=False)
    demo.to_csv(reports/'demographics.csv',index_label='record_id')
    np.savez_compressed(reports/'case_weights.npz',weights=weights,record_ids=train.index.to_numpy(dtype=str))
    save_json(reports/'results.json',{'protocol_sha256':digest(PROTOCOL),'cases':len(train),'prediction_rows':len(subset),
                                     'group_metric_rows':len(table),'disparity_rows':len(gaps),'resamples':len(weights),
                                     'weights_sha256':digest(reports/'case_weights.npz'),'holdout_scored':False,
                                     'external_used':False,'model_changed':False,'fairness_established':False,
                                     'source_hashes':{p:digest(ROOT/p) for p in ['src/models/fairness_review.py','src/models/review_inputs.py']}})
    return table,gaps


if __name__=='__main__':run_review()
