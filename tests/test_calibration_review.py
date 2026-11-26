"""Nested calibration isolation, frozen choices, score bins and decision gates."""

import builtins
import io
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.config import settings
from src.data.preprocessing import build_preprocessor
from src.models import calibration_review as study
from src.models.evaluation_integrity import recorded_folds, validate_cv


@pytest.fixture
def source():
    rng = np.random.default_rng(73)
    rows = []
    for site in range(4):
        for i in range(18):
            row = {name: float(rng.uniform(1, 10)) for name in settings.ALL_FEATURE_COLUMNS}
            row.update(age=20 + site * 18 + i, sex=i % 2, cp=i % 4 + 1,
                       fbs=i % 2, restecg=i % 3, exang=i % 2, slope=i % 3 + 1,
                       ca=i % 4, thal=[3, 6, 7][i % 3], target=i % 2,
                       site=f'center{site}', record_id=f'synthetic-{site}-{i}')
            rows.append(row)
    return pd.DataFrame(rows).set_index('record_id', drop=False)


def template():
    return Pipeline([('preprocessor', build_preprocessor()),
                     ('classifier', LogisticRegression(C=.1, max_iter=500, random_state=42))])


def test_method_selection_ties_prefer_unmodified_score():
    frame = pd.DataFrame([{'method': m, 'fold': f, 'brier_score': .2}
                          for m in study.METHODS for f in [1, 2]])
    assert study.choose_method(frame) == 'raw'
    frame.loc[frame.method == 'sigmoid', 'brier_score'] = .19
    assert study.choose_method(frame) == 'sigmoid'
    with pytest.raises(ValueError):
        study.choose_method(frame[frame.method != 'raw'])


def test_threshold_selection_uses_macro_folds_and_fixed_tie_order():
    rows = pd.DataFrame([{'method': 'raw', 'fold': f, 'threshold': t, 'balanced_accuracy': .75}
                         for f in [1, 2] for t in [.4, .6, .7]])
    assert study.choose_threshold(rows, 'raw') == .4
    rows.loc[rows.threshold == .7, 'balanced_accuracy'] = .8
    assert study.choose_threshold(rows, 'raw') == .7


def test_reliability_bins_include_edges_and_empty_bins():
    bins = study.reliability_bins([0, 1, 1, 0], [0, .1, 1, .999])
    assert len(bins) == 10 and sum(row['n'] for row in bins) == 4
    assert bins[0]['n'] == 1 and bins[1]['n'] == 1 and bins[-1]['n'] == 2
    assert bins[2]['n'] == 0 and bins[2]['observed_fraction'] is None
    assert bins[-1]['observed_fraction'] == .5


@pytest.mark.parametrize('probabilities', [[np.nan], [np.inf], [-.1], [1.1]])
def test_invalid_reliability_scores_fail_closed(probabilities):
    with pytest.raises(ValueError):
        study.reliability_bins([1], probabilities)


def test_brier_reduction_alone_cannot_pass_gate():
    plan = study.load_protocol()
    rows = []
    for scheme in plan['outer_designs']:
        for stage, brier, loss in [('raw_native', .20, .6), ('selected_0.5', .18, .7)]:
            rows.append({'scheme': scheme, 'stage': stage, 'brier_score': brier,
                         'log_loss': loss, 'roc_auc': .8})
    summary = pd.DataFrame(rows)
    assert not study.improvement_gate(summary, plan)['passed']
    summary.loc[summary.stage == 'selected_0.5', 'log_loss'] = .59
    assert study.improvement_gate(summary, plan)['passed']


@pytest.mark.parametrize('by_site', [False, True])
def test_nested_paths_exclude_outer_rows_and_reproduce_saved_predictions(source, tmp_path, monkeypatch, by_site):
    plan = study.load_protocol()
    fit, val = study.evaluation_folds(source, by_site=by_site, n_splits=3)[0]
    train, validation = source.iloc[fit], source.iloc[val]
    fitted_memberships = []
    real_fit = Pipeline.fit
    real_rows = study.method_rows
    directory = tmp_path / 'models'

    def tracked_fit(pipeline, X, y, **kwargs):
        ids = set(X.index)
        assert ids <= set(train.index) and not ids & set(validation.index)
        fitted_memberships.append(ids)
        return real_fit(pipeline, X, y, **kwargs)

    def guarded_rows(models, frame, fold):
        if set(frame.index) == set(validation.index):
            assert (directory / 'selection.json').exists()
            assert (directory / 'bundle.joblib').exists()
        return real_rows(models, frame, fold)

    def guard(opener):
        def wrapped(path, *args, **kwargs):
            assert '/data/external/' not in str(path) and 'shared_features_external_v1' not in str(path)
            return opener(path, *args, **kwargs)
        return wrapped

    with monkeypatch.context() as patch, threadpool_limits(limits=1):
        patch.setattr(Pipeline, 'fit', tracked_fit)
        patch.setattr(study, 'method_rows', guarded_rows)
        patch.setattr(builtins, 'open', guard(builtins.open))
        patch.setattr(io, 'open', guard(io.open))
        result = study.run_outer(train, validation, plan, directory, by_site=by_site,
                                 outer_number=1, template=template())
    decision = json.loads((directory / 'selection.json').read_text())
    folds = recorded_folds(train, decision['inner_paths'])
    validate_cv(train, folds, by_site=by_site, forbidden_ids=validation.index)
    for path in decision['inner_paths']:
        local = train.loc[path['train_ids']]
        assert set(local.index) in fitted_memberships
        local_folds = recorded_folds(local, path['calibration_folds'])
        validate_cv(local, local_folds, by_site=by_site,
                    forbidden_ids=set(path['validation_ids']) | set(validation.index))
        for inner in path['calibration_folds']:
            assert set(inner['train_ids']) in fitted_memberships
    assert study.choose_method(study.summarize_methods(pd.read_csv(directory / 'inner_predictions.csv'))) == decision['selected_method']
    assert study.choose_threshold(pd.read_csv(directory / 'inner_threshold_scan.csv'), decision['selected_method']) == decision['selected_threshold']
    with threadpool_limits(limits=1):
        restored = joblib.load(directory / 'bundle.joblib')
        reproduced = real_rows(restored, validation, 1)
    pd.testing.assert_frame_equal(pd.DataFrame(reproduced), pd.DataFrame(result['method_predictions']))
    # Calibrated ensemble=False refits its base estimator on all outer-training rows.
    for method in study.METHODS:
        fitted = restored[method] if method == 'raw' else restored[method].calibrated_classifiers_[0].estimator
        imputer = fitted.named_steps['preprocessor'].named_transformers_['num'].named_steps['imputer']
        np.testing.assert_array_equal(imputer.statistics_, train[settings.NUMERICAL_FEATURES].median().to_numpy())


def test_outer_label_changes_do_not_change_selection_or_scores(source, tmp_path):
    plan = study.load_protocol()
    fit, val = study.evaluation_folds(source, by_site=True)[0]
    train, validation = source.iloc[fit], source.iloc[val]
    altered = validation.copy()
    altered.target = 1 - altered.target
    with threadpool_limits(limits=1):
        one = study.run_outer(train, validation, plan, tmp_path / 'one', by_site=True,
                              outer_number=1, template=template())
        two = study.run_outer(train, altered, plan, tmp_path / 'two', by_site=True,
                              outer_number=1, template=template())
    assert one['frozen_hashes']['selection.json'] == two['frozen_hashes']['selection.json']
    assert one['selected_threshold'] == two['selected_threshold']
    np.testing.assert_array_equal([r['probability'] for r in one['method_predictions']],
                                  [r['probability'] for r in two['method_predictions']])
