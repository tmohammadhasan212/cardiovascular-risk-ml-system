"""Pinned source-only inputs shared by the demographic/diagnostic reviews."""

import json
from src.models.missingness_study import ROOT, digest, source_partitions
from src.models.evaluation_integrity import recorded_folds, validate_cv


def load_plan(name):
    path=ROOT/f'experiments/{name}.json'
    plan=json.loads(path.read_text())
    for key in ['source_cohort','source_partition_report','parent_results','parent_predictions']:
        if digest(ROOT/plan[key])!=plan[key+'_sha256']:
            raise ValueError(f'Pinned review input changed: {key}')
    for name,expected in plan['preserved_files'].items():
        if digest(ROOT/name)!=expected:raise ValueError(f'Protected historical file changed: {name}')
    return plan


def populations(plan):
    train,holdout=source_partitions(plan)
    parent=json.loads((ROOT/plan['parent_results']).read_text())
    if parent['training_ids']!=train.index.tolist():raise ValueError('Parent source membership differs')
    for scheme in ['stratified_split','held_out_site']:
        folds=[f for f in parent['folds'] if f['scheme']==scheme]
        validate_cv(train,recorded_folds(train,folds,'training_ids'),by_site=scheme=='held_out_site',forbidden_ids=holdout.index)
    return train,holdout,parent
