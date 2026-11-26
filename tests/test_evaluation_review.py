"""Fail-closed folds, source-only fitting, frozen choices and seed semantics."""
import builtins
import io
import json
import joblib
import numpy as np
import pytest
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from src.models import evaluation_review as review
from src.models.evaluation_integrity import audit_history, recorded_folds, validate_cv, validate_split
from src.models.missingness_study import source_partitions

@pytest.fixture
def source():
    return source_partitions(review.load_protocol())

def small_specs(protocol, seed):
    specs = review.seeded_specs(protocol, seed)
    return {name: (specs[name][0], {k: v[:1] for k, v in specs[name][1].items()})
            for name in ['Logistic Regression', 'Decision Tree']}

def test_original_budget_and_explicit_estimator_seed():
    specs = review.seeded_specs(review.load_protocol(), 73)
    assert len(specs) == 7 and {len(ParameterGrid(grid)) for _, grid in specs.values()} == {4}
    for pipeline, _ in specs.values():
        params = pipeline.named_steps['classifier'].get_params()
        if 'random_state' in params:
            assert params['random_state'] == 73

@pytest.mark.parametrize('fit,val', [
    ([0,0],[1,2]), ([-1,0],[1,2]), ([0,9999],[1,2]),
    ([0.,1.],[2,3]), ([True,False],[2,3]), ([[0,1]],[2,3]),
    ([],[0,1]), ([0,1],[1,2]),
])
def test_bad_positions_rejected_before_fitting(source, fit, val):
    with pytest.raises(ValueError):
        validate_split(source[0], fit, val)

def test_coverage_forbidden_ids_and_group_separation(source):
    train, heldout = source
    folds = review.evaluation_folds(train, by_site=False, n_splits=3, split_seed=17, forbidden_ids=heldout.index)
    validate_cv(train, folds)
    with pytest.raises(ValueError, match='exactly once'):
        validate_cv(train, [folds[0],folds[0],folds[2]])
    with pytest.raises(ValueError, match='Forbidden'):
        validate_cv(train, folds, forbidden_ids=[train.index[0]])
    with pytest.raises(ValueError, match='centers overlap'):
        validate_cv(train, folds, by_site=True)
    for a,b in review.evaluation_folds(train, by_site=True):
        assert not set(train.iloc[a].site) & set(train.iloc[b].site)

def test_feature_duplicates_and_unknown_memberships_rejected(source):
    train,_ = source
    frame = train.iloc[:20].copy()
    frame.iloc[19] = frame.iloc[0]
    with pytest.raises(ValueError, match='feature overlap'):
        validate_split(frame, np.arange(10), np.arange(10,20))
    with pytest.raises(ValueError, match='Unknown'):
        recorded_folds(train, [{'train_ids':['unknown:1'],'validation_ids':[train.index[0]]}])

def test_split_seeds_change_random_partitions_not_site_partitions(source):
    train,_ = source
    a = review.evaluation_folds(train, by_site=False, n_splits=5, split_seed=17)
    b = review.evaluation_folds(train, by_site=False, n_splits=5, split_seed=73)
    assert not np.array_equal(a[0][1],b[0][1])
    a = review.evaluation_folds(train, by_site=True, split_seed=17)
    b = review.evaluation_folds(train, by_site=True, split_seed=73)
    assert all(np.array_equal(x[1],y[1]) for x,y in zip(a,b))

def test_historical_audit_identifies_reused_populations(tmp_path):
    audit = audit_history(tmp_path)
    assert audit['status'] == 'passed' and len(audit['partitions']) == 5
    assert audit['partitions'][0]['combined_holdout_rows_used_as_training_in_this_historical_partition'] == 0
    assert all(p['combined_holdout_rows_used_as_training_in_this_historical_partition'] > 0 for p in audit['partitions'][1:])

def test_nested_review_never_fits_or_scores_holdout_or_external(source,tmp_path,monkeypatch):
    train,heldout = source
    p = review.load_protocol()
    p = {**p,'stratified_stability':{**p['stratified_stability'],'split_seeds':[17],'outer_folds':3,'inner_folds':2},
         'site_stability':{**p['site_stability'],'estimator_seeds':[17]}}
    real_fit,real_eval = Pipeline.fit,review.evaluate_pipeline
    fits = []
    def tracked_fit(self,X,y,**kwargs):
        assert set(X.index) <= set(train.index) and not set(X.index) & set(heldout.index)
        fits.append(set(X.index))
        return real_fit(self,X,y,**kwargs)
    def guarded_eval(model,frame):
        assert not set(frame.index) & set(heldout.index)
        with monkeypatch.context() as patch:
            patch.setattr(Pipeline,'fit',lambda *a,**k: pytest.fail('Evaluation must not refit'))
            return real_eval(model,frame)
    def guard(opener):
        def call(path,*args,**kwargs):
            assert '/data/external/' not in str(path) and 'shared_features_external_v1' not in str(path)
            return opener(path,*args,**kwargs)
        return call
    with monkeypatch.context() as patch:
        patch.setattr(Pipeline,'fit',tracked_fit)
        patch.setattr(review,'evaluate_pipeline',guarded_eval)
        patch.setattr(builtins,'open',guard(builtins.open))
        patch.setattr(io,'open',guard(io.open))
        result = review.run_review(tmp_path/'reports',tmp_path/'models',protocol=p,spec_factory=small_specs)
    assert len(result['folds']) == 7 and not result['holdout_scored'] and not result['deployment_changed']
    for f in result['folds']:
        directory = tmp_path/'models'/f['scheme']/f"seed_{f['repeat_seed']}"/f"fold_{f['outer_fold']}"
        d = json.loads((directory/'selection.json').read_text())
        assert set(d['training_ids']) == set(f['training_ids']) and set(f['training_ids']) in fits
        for inner in d['selection']['folds']:
            assert set(inner['train_ids']) in fits
            assert not set(f['validation_ids']) & (set(inner['train_ids']) | set(inner['validation_ids']))
        with threadpool_limits(limits=1):
            bundle = joblib.load(directory/'bundle.joblib')
            assert real_eval(bundle['selected'],train.loc[f['validation_ids']]) == f['evaluations']['selected']
        assert f['evaluations']['dummy']['metrics']['roc_auc'] == .5
        assert f['evaluations']['dummy']['metrics']['balanced_accuracy'] == .5

def test_outer_label_changes_cannot_change_frozen_selection(source,tmp_path,monkeypatch):
    train,_ = source
    fit,val = review.evaluation_folds(train,by_site=True)[0]
    a,b = train.iloc[fit],train.iloc[val]
    inner = review.evaluation_folds(a,by_site=True)
    p = review.load_protocol()
    real_eval = review.evaluate_pipeline
    directory = tmp_path/'one'
    def frozen_eval(model,frame):
        assert (directory/'selection.json').exists() and (directory/'bundle.joblib').exists()
        return real_eval(model,frame)
    with monkeypatch.context() as patch,threadpool_limits(limits=1):
        patch.setattr(review,'evaluate_pipeline',frozen_eval)
        one = review.run_outer(a,b,inner,p,small_specs(p,42),directory,by_site=True)
    altered = b.copy()
    altered.target = 1-altered.target
    with threadpool_limits(limits=1):
        two = review.run_outer(a,altered,inner,p,small_specs(p,42),tmp_path/'two',by_site=True)
    assert one['selection_sha256'] == two['selection_sha256']
    assert one['selected_family'] == two['selected_family'] and one['best_params'] == two['best_params']
