"""Verify nested memberships, saved predictions, selections and protected artifacts."""

import json
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import settings
from src.models import calibration_review as study
from src.models.evaluation_integrity import recorded_folds, validate_cv
from src.models.missingness_study import ROOT, digest, source_partitions


def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip')


def same_frame(actual, expected):
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True),
                                  check_dtype=False, check_exact=False, rtol=0, atol=1e-12)


def validate(reports=study.REPORTS, artifacts=study.ARTIFACTS):
    plan = study.load_protocol()  # Includes all 163 protected historical file hashes.
    train, holdout = source_partitions(plan)
    result = json.loads((reports / 'results.json').read_text())
    assert result['protocol_sha256'] == digest(study.PROTOCOL) == digest(reports / 'frozen_protocol.json')
    assert result['source_sha256'] == digest(study.__file__)
    assert not any(result[key] for key in ('holdout_scored', 'external_read', 'deployment_changed'))
    assert result['training_ids'] == train.index.tolist()
    assert result['forbidden_holdout_ids'] == holdout.index.tolist()
    assert len(result['folds']) == plan['planned_outer_evaluations']
    metrics_rows, prediction_rows, method_rows, scan_rows, bin_rows = [], [], [], [], []
    inner_count, calibration_count = 0, 0
    with threadpool_limits(limits=1):
        for fold in result['folds']:
            scheme, number = fold['scheme'], fold['outer_fold']
            by_site = scheme == 'held_out_site'
            directory = artifacts / scheme / f'fold_{number}'
            for filename, expected in fold['frozen_hashes'].items():
                assert digest(directory / filename) == expected
            decision = json.loads((directory / 'selection.json').read_text())
            assert decision['protocol_sha256'] == digest(study.PROTOCOL)
            assert decision['training_ids'] == fold['training_ids']
            assert decision['inner_predictions_sha256'] == digest(directory / 'inner_predictions.csv')
            assert decision['inner_threshold_scan_sha256'] == digest(directory / 'inner_threshold_scan.csv')
            source = train.loc[fold['training_ids']]
            validation = train.loc[fold['validation_ids']]
            forbidden = set(validation.index) | set(holdout.index)
            inner = recorded_folds(source, decision['inner_paths'])
            validate_cv(source, inner, by_site=by_site, forbidden_ids=forbidden)
            inner_count += len(inner)
            for path in decision['inner_paths']:
                local = source.loc[path['train_ids']]
                cal = recorded_folds(local, path['calibration_folds'])
                validate_cv(local, cal, by_site=by_site,
                            forbidden_ids=forbidden | set(path['validation_ids']))
                calibration_count += len(cal)
            cal = recorded_folds(source, decision['outer_training_calibration_folds'])
            validate_cv(source, cal, by_site=by_site, forbidden_ids=forbidden)
            calibration_count += len(cal)
            inner_predictions = read_csv(directory / 'inner_predictions.csv')
            for method, group in inner_predictions.groupby('method'):
                assert sorted(group.record_id) == sorted(source.index)
                for path_number, path in enumerate(decision['inner_paths'], 1):
                    sub = group[group.fold == path_number].set_index('record_id')
                    assert sub.index.tolist() == path['validation_ids']
                    np.testing.assert_array_equal(sub.target, source.loc[sub.index].target)
            assert set(inner_predictions.method) == set(study.METHODS)
            chosen = study.choose_method(study.summarize_methods(inner_predictions))
            assert chosen == decision['selected_method'] == fold['selected_method']
            reproduced_scan = study.threshold_scan(inner_predictions, plan['threshold_grid'])
            same_frame(read_csv(directory / 'inner_threshold_scan.csv'), reproduced_scan)
            assert study.choose_threshold(reproduced_scan, chosen) == decision['selected_threshold'] == fold['selected_threshold']
            bundle = joblib.load(directory / 'bundle.joblib')
            assert set(bundle) == set(study.METHODS)
            for method, fitted in bundle.items():
                base = fitted if method == 'raw' else fitted.calibrated_classifiers_[0].estimator
                assert base.named_steps['classifier'].get_params() == plan['base_classifier']
                imputer = base.named_steps['preprocessor'].named_transformers_['num'].named_steps['imputer']
                np.testing.assert_array_equal(imputer.statistics_, source[settings.NUMERICAL_FEATURES].median().fillna(0))
                if method != 'raw':
                    assert fitted.ensemble is False and fitted.method == method
            rows = study.method_rows(bundle, validation, number)
            values, predictions = study.evaluate_stages(rows, decision)
            context = {'scheme': scheme, 'outer_fold': number}
            metrics_rows.extend({**context, **v} for v in values)
            prediction_rows.extend({**context, **v} for v in predictions)
            method_rows.extend({**context, **v} for v in rows)
            scan_rows.extend({**context, **v} for v in study.threshold_scan(rows, plan['threshold_grid']).to_dict('records'))
        for scheme, design in plan['outer_designs'].items():
            folds = [fold for fold in result['folds'] if fold['scheme'] == scheme]
            assert len(folds) == design['folds']
            validate_cv(train, recorded_folds(train, folds, 'training_ids'),
                        by_site=scheme == 'held_out_site', forbidden_ids=holdout.index)
        # Prespecified first fold of each design, repeated as a reproducibility check only.
        refits = []
        with TemporaryDirectory(prefix='cardio-calibration-repro-') as temp:
            for scheme in plan['outer_designs']:
                fold = next(f for f in result['folds'] if f['scheme'] == scheme and f['outer_fold'] == 1)
                repeated = study.run_outer(train.loc[fold['training_ids']], train.loc[fold['validation_ids']],
                                           plan, study.Path(temp) / scheme, by_site=scheme == 'held_out_site',
                                           outer_number=1, template=joblib.load(ROOT / plan['base_model_path']),
                                           forbidden_ids=holdout.index)
                assert repeated['frozen_hashes']['selection.json'] == fold['frozen_hashes']['selection.json']
                stored = [r for r in method_rows if r['scheme'] == scheme and r['outer_fold'] == 1]
                expected = pd.DataFrame(stored).drop(columns=['scheme', 'outer_fold'])
                same_frame(pd.DataFrame(repeated['method_predictions']), expected)
                refits.append({'scheme': scheme, 'outer_fold': 1, 'selection_and_predictions_reproduced': True})
    actual_metrics = read_csv(reports / 'outer_metrics.csv')
    same_frame(actual_metrics, pd.DataFrame(metrics_rows))
    same_frame(read_csv(reports / 'predictions.csv'), pd.DataFrame(prediction_rows))
    same_frame(read_csv(reports / 'method_predictions.csv'), pd.DataFrame(method_rows))
    same_frame(read_csv(reports / 'threshold_analysis.csv'), pd.DataFrame(scan_rows))
    summary = actual_metrics.groupby(['scheme', 'stage'], sort=True)[list(study.METRICS)].mean().reset_index()
    same_frame(read_csv(reports / 'summary.csv'), summary)
    sd = actual_metrics.groupby(['scheme', 'stage'], sort=True)[list(study.METRICS)].std(ddof=0).reset_index()
    same_frame(read_csv(reports / 'fold_sd.csv'), sd)
    decision = study.improvement_gate(summary, plan)
    assert decision == result['decision'] == json.loads((reports / 'decision.json').read_text())
    scores = pd.DataFrame(method_rows)
    for (scheme, fold, method), group in scores.groupby(['scheme', 'outer_fold', 'method'], sort=True):
        bin_rows.extend({'scheme': scheme, 'outer_fold': fold, 'method': method, 'scope': 'fold', **b}
                        for b in study.reliability_bins(group.target, group.probability))
    for (scheme, method), group in scores.groupby(['scheme', 'method'], sort=True):
        assert len(group) == len(train) and group.record_id.nunique() == len(train)
        bin_rows.extend({'scheme': scheme, 'outer_fold': 0, 'method': method, 'scope': 'pooled_oof', **b}
                        for b in study.reliability_bins(group.target, group.probability))
    same_frame(read_csv(reports / 'reliability_bins.csv'), pd.DataFrame(bin_rows))
    assert len(prediction_rows) == 8808 and len(method_rows) == 4404
    assert not set(scores.record_id) & set(holdout.index)
    source_files = ['src/models/calibration_review.py', 'src/models/plot_calibration_review.py',
                    'src/models/validate_calibration_review.py', 'tests/test_calibration_review.py']
    evidence = {
        'status': 'passed', 'outer_evaluations': len(result['folds']),
        'inner_selection_folds_checked': inner_count, 'calibration_folds_checked': calibration_count,
        'saved_models_reloaded': len(result['folds']) * 3, 'predictions_reproduced': len(method_rows),
        'stage_predictions_reproduced': len(prediction_rows), 'representative_refits': refits,
        'protected_historical_files_unchanged': len(plan['preserved_files']),
        'threshold_scans_and_reliability_bins_recomputed': True, 'holdout_scored': False,
        'external_scored': False, 'deployment_changed': False,
        'source_hashes': {name: digest(ROOT / name) for name in source_files},
        'gate_passed': decision['passed'],
    }
    study.save_json(reports / 'validation.json', evidence)
    print(json.dumps(evidence, indent=2))
    return evidence


if __name__ == '__main__':
    validate()
