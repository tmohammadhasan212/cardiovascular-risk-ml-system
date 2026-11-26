"""Source-only nested calibration and threshold assessment of fixed AdaBoost."""

import importlib.metadata
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from threadpoolctl import threadpool_limits

from src.config import settings
from src.data.multicenter import model_xy
from src.models.evaluation_review import evaluation_folds
from src.models.missingness_study import ROOT, digest, metrics, source_partitions
from src.models.selection import assert_disjoint

PROTOCOL = ROOT / 'experiments/calibration_review_v1.json'
REPORTS = ROOT / 'data/reports/calibration_review_v1'
ARTIFACTS = ROOT / 'models/calibration_review_v1'
METHODS = ('raw', 'sigmoid', 'isotonic')
METRICS = ('brier_score', 'log_loss', 'roc_auc', 'accuracy', 'balanced_accuracy',
           'recall', 'specificity', 'precision', 'f1')


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_protocol():
    plan = json.loads(PROTOCOL.read_text())
    for key in ('source_cohort', 'source_partition_report'):
        if digest(ROOT / plan[key]) != plan[key + '_sha256']:
            raise ValueError(f'Pinned input changed: {key}')
    if digest(ROOT / plan['base_model_path']) != plan['base_model_sha256']:
        raise ValueError('Active reference changed')
    for name, expected in plan['preserved_files'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Protected historical artifact changed: {name}')
    return plan


def membership(frame, folds):
    return [{'train_ids': frame.iloc[a].index.tolist(),
             'validation_ids': frame.iloc[b].index.tolist()} for a, b in folds]


def fit_methods(train, *, by_site, seed, template, forbidden_ids=()):
    """Only the local fit population enters preprocessing and calibration CV."""
    folds = evaluation_folds(train, by_site=by_site, n_splits=3,
                             split_seed=seed, forbidden_ids=forbidden_ids)
    X, y = model_xy(train)
    models = {'raw': clone(template).fit(X, y)}
    for method in METHODS[1:]:
        models[method] = CalibratedClassifierCV(
            estimator=clone(template), method=method, cv=folds,
            ensemble=False, n_jobs=1,
        ).fit(X, y)
    return models, membership(train, folds)


def method_rows(models, validation, fold):
    X, y = model_xy(validation)
    rows = []
    for method, fitted in models.items():
        probabilities = fitted.predict_proba(X)[:, 1]
        native = fitted.predict(X)
        for rid, site, target, probability, predicted in zip(
                validation.index, validation.site, y, probabilities, native):
            rows.append({'record_id': str(rid), 'site': str(site), 'target': int(target),
                         'fold': fold, 'method': method, 'probability': float(probability),
                         'native_prediction': int(predicted)})
    return rows


def summarize_methods(rows):
    frame = pd.DataFrame(rows)
    output = []
    for (method, fold), group in frame.groupby(['method', 'fold'], sort=True):
        value = metrics(group.target, group.probability >= .5, group.probability)
        output.append({'method': method, 'fold': int(fold), **{m: value[m] for m in METRICS}})
    return pd.DataFrame(output)


def choose_method(inner_metrics):
    values = inner_metrics.groupby('method').brier_score.mean().to_dict()
    if set(values) != set(METHODS) or not np.isfinite(list(values.values())).all():
        raise ValueError('Incomplete or nonfinite method selection scores')
    best = min(values.values())
    return next(method for method in METHODS if values[method] <= best + 1e-12)


def threshold_scan(rows, thresholds):
    frame = pd.DataFrame(rows)
    output = []
    for (method, fold), group in frame.groupby(['method', 'fold'], sort=True):
        for threshold in thresholds:
            values = metrics(group.target, group.probability >= threshold, group.probability)
            output.append({'method': method, 'fold': int(fold), 'threshold': float(threshold),
                           **{m: values[m] for m in METRICS}, **values['confusion_matrix']})
    return pd.DataFrame(output)


def choose_threshold(scan, method):
    values = scan[scan.method == method].groupby('threshold').balanced_accuracy.mean()
    best = values.max()
    ties = values.index[values >= best - 1e-12]
    return float(min(ties, key=lambda t: (round(abs(t - .5), 12), t)))


def fit_decision(train, plan, *, by_site, outer_number, template, forbidden_ids=()):
    folds = evaluation_folds(train, by_site=by_site, n_splits=3,
                             split_seed=10000 + outer_number, forbidden_ids=forbidden_ids)
    rows, paths = [], []
    for number, (fit, val) in enumerate(folds, 1):
        local, validation = train.iloc[fit], train.iloc[val]
        forbidden = set(forbidden_ids) | set(validation.index)
        models, calibration = fit_methods(
            local, by_site=by_site, seed=20000 + 100 * outer_number + number,
            template=template, forbidden_ids=forbidden,
        )
        rows.extend(method_rows(models, validation, number))
        paths.append({'train_ids': local.index.tolist(), 'validation_ids': validation.index.tolist(),
                      'calibration_folds': calibration})
    inner_metrics = summarize_methods(rows)
    method = choose_method(inner_metrics)
    scan = threshold_scan(rows, plan['threshold_grid'])
    threshold = choose_threshold(scan, method)
    models, calibration = fit_methods(
        train, by_site=by_site, seed=30000 + outer_number,
        template=template, forbidden_ids=forbidden_ids,
    )
    decision = {
        'protocol_sha256': digest(PROTOCOL), 'training_ids': train.index.tolist(),
        'selected_method': method, 'selected_threshold': threshold,
        'selection_mean_brier': inner_metrics.groupby('method').brier_score.mean().to_dict(),
        'inner_paths': paths, 'outer_training_calibration_folds': calibration,
    }
    return models, decision, rows, scan


def evaluate_stages(rows, decision):
    frame = pd.DataFrame(rows)
    chosen, threshold = decision['selected_method'], decision['selected_threshold']
    definitions = [('raw_native', 'raw', None), ('raw_0.5', 'raw', .5),
                   ('sigmoid_0.5', 'sigmoid', .5), ('isotonic_0.5', 'isotonic', .5),
                   ('selected_0.5', chosen, .5), ('selected_tuned', chosen, threshold)]
    metric_rows, predictions = [], []
    for stage, method, cutoff in definitions:
        group = frame[frame.method == method].copy()
        pred = group.native_prediction.to_numpy() if cutoff is None else (group.probability >= cutoff).astype(int).to_numpy()
        value = metrics(group.target, pred, group.probability)
        metric_rows.append({'stage': stage, 'method': method, 'threshold': cutoff,
                            **{m: value[m] for m in METRICS}, **value['confusion_matrix']})
        group['prediction'] = pred
        group['stage'] = stage
        group['threshold'] = cutoff
        group['error_type'] = np.where(group.target == pred, 'correct', np.where(group.target == 1, 'FN', 'FP'))
        predictions.extend(group.to_dict('records'))
    return metric_rows, predictions


def run_outer(train, validation, plan, directory, *, by_site, outer_number, template, forbidden_ids=()):
    assert_disjoint(train, validation)
    forbidden = set(forbidden_ids) | set(validation.index)
    models, decision, inner, scan = fit_decision(
        train, plan, by_site=by_site, outer_number=outer_number,
        template=template, forbidden_ids=forbidden,
    )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inner).to_csv(directory / 'inner_predictions.csv', index=False)
    scan.to_csv(directory / 'inner_threshold_scan.csv', index=False)
    decision['inner_predictions_sha256'] = digest(directory / 'inner_predictions.csv')
    decision['inner_threshold_scan_sha256'] = digest(directory / 'inner_threshold_scan.csv')
    save_json(directory / 'selection.json', decision)
    joblib.dump(models, directory / 'bundle.joblib')
    frozen = {name: digest(directory / name) for name in
              ('selection.json', 'bundle.joblib', 'inner_predictions.csv', 'inner_threshold_scan.csv')}
    # Outer predictions/labels are accessed only after the decision and models are saved.
    rows = method_rows(models, validation, outer_number)
    values, predictions = evaluate_stages(rows, decision)
    if any(digest(directory / name) != expected for name, expected in frozen.items()):
        raise ValueError('Frozen artifacts changed during outer evaluation')
    return {'training_ids': train.index.tolist(), 'validation_ids': validation.index.tolist(),
            'selected_method': decision['selected_method'], 'selected_threshold': decision['selected_threshold'],
            'frozen_hashes': frozen, 'metrics': values, 'predictions': predictions, 'method_predictions': rows}


def reliability_bins(target, probability, bins=10):
    target, probability = np.asarray(target), np.asarray(probability, dtype=float)
    if len(target) != len(probability) or not len(target) or not np.isin(target, [0, 1]).all():
        raise ValueError('Invalid reliability labels')
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError('Invalid reliability scores')
    positions = np.minimum((probability * bins).astype(int), bins - 1)
    result = []
    for i in range(bins):
        mask = positions == i
        n = int(mask.sum())
        result.append({'bin': i, 'lower': i / bins, 'upper': (i + 1) / bins,
                       'n': n, 'positives': int(target[mask].sum()),
                       'mean_score': float(probability[mask].mean()) if n else None,
                       'observed_fraction': float(target[mask].mean()) if n else None})
    return result


def improvement_gate(summary, plan):
    limits = plan['improvement_gate']
    decisions = []
    for scheme in sorted(summary.scheme.unique()):
        values = summary[summary.scheme == scheme].set_index('stage')
        baseline, selected = values.loc['raw_native'], values.loc['selected_0.5']
        delta = {m: float(selected[m] - baseline[m]) for m in ('brier_score', 'log_loss', 'roc_auc')}
        passed = (delta['brier_score'] <= -limits['minimum_brier_reduction']
                  and delta['log_loss'] <= limits['maximum_log_loss_increase']
                  and delta['roc_auc'] >= -limits['maximum_auc_loss'])
        decisions.append({'scheme': scheme, 'selected_minus_raw': delta, 'passed': bool(passed)})
    return {'passed': all(r['passed'] for r in decisions), 'designs': decisions,
            'deployment_changed': False, 'clinical_calibration_established': False}


def write_reports(folds, reports, plan):
    metric_rows, predictions, method_rows_all, thresholds, bins = [], [], [], [], []
    for fold in folds:
        context = {'scheme': fold['scheme'], 'outer_fold': fold['outer_fold']}
        metric_rows.extend({**context, **v} for v in fold['metrics'])
        predictions.extend({**context, **v} for v in fold['predictions'])
        method_rows_all.extend({**context, **v} for v in fold['method_predictions'])
        thresholds.extend({**context, **v} for v in threshold_scan(fold['method_predictions'], plan['threshold_grid']).to_dict('records'))
    metrics_frame = pd.DataFrame(metric_rows)
    summary = metrics_frame.groupby(['scheme', 'stage'], sort=True)[list(METRICS)].mean().reset_index()
    sd = metrics_frame.groupby(['scheme', 'stage'], sort=True)[list(METRICS)].std(ddof=0).reset_index()
    score_frame = pd.DataFrame(method_rows_all)
    for group_keys, group in score_frame.groupby(['scheme', 'outer_fold', 'method'], sort=True):
        bins.extend({'scheme': group_keys[0], 'outer_fold': group_keys[1], 'method': group_keys[2],
                     'scope': 'fold', **row} for row in reliability_bins(group.target, group.probability))
    for (scheme, method), group in score_frame.groupby(['scheme', 'method'], sort=True):
        bins.extend({'scheme': scheme, 'outer_fold': 0, 'method': method, 'scope': 'pooled_oof', **row}
                    for row in reliability_bins(group.target, group.probability))
    for name, frame in [('outer_metrics', metrics_frame), ('summary', summary), ('fold_sd', sd),
                        ('predictions', pd.DataFrame(predictions)), ('method_predictions', score_frame),
                        ('threshold_analysis', pd.DataFrame(thresholds)), ('reliability_bins', pd.DataFrame(bins))]:
        frame.to_csv(reports / f'{name}.csv', index=False)
    gate = improvement_gate(summary, plan)
    save_json(reports / 'decision.json', gate)
    lines = ['# Weakness 6: calibration and threshold review', '',
             'Fixed incumbent AdaBoost specification; source-only nested calibration selection. No new holdout or external scoring, and no release promotion.', '',
             '| Design | Stage | Brier | Log loss | AUC | Balanced accuracy |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for row in summary.to_dict('records'):
        lines.append(f"| {row['scheme']} | {row['stage']} | {row['brier_score']:.4f} | {row['log_loss']:.4f} | {row['roc_auc']:.4f} | {row['balanced_accuracy']:.4f} |")
    lines += ['', f"Predeclared historical improvement gate: **{'passed' if gate['passed'] else 'failed'}**.", '',
              'Both designs must reduce Brier by at least 0.005, increase log loss by no more than 0.01 and lose no more than 0.01 AUC for the inner-selected calibration procedure versus raw scores. Threshold tuning cannot change these score-quality criteria.', '',
              '## Frozen outer choices', '', '| Design | Fold | Method | Threshold |', '| --- | ---: | --- | ---: |']
    lines.extend(f"| {f['scheme']} | {f['outer_fold']} | {f['selected_method']} | {f['selected_threshold']:.2f} |" for f in folds)
    lines += ['', '## Limits', '',
              'Only 734 source cases, each evaluated once per design. The 1,468 design-specific observations and multiple method/stage rows are not new patients. Nine dependent folds do not supply independent confidence intervals. Source-mixture and excluded-center estimands differ.',
              'Base configuration and prior findings were informed by these historical records. This is conditional fixed-specification assessment, not unbiased validation of original model selection. Isotonic calibration is exploratory with fewer than 1000 calibration cases and can overfit, create ties or exact 0/1 scores with high log loss.',
              'Brier/log loss measure overall probabilistic quality, not calibration alone. Reliability diagrams pool distinct fitted score scales; per-fold bins and counts are retained. Empty bins are missing, not zero event rates. No future-center or personal-probability guarantee follows.',
              'Thresholds 0.35/0.65 and the full fixed grid are descriptive research comparisons. Only inner OOF scores select selected_tuned thresholds, before outer scoring. Equal-class balanced accuracy is not clinical utility or validated action guidance.',
              'The active release, uncalibrated application semantics, history and old reports remain unchanged. A passed historical gate would still require compatible fresh validation before release adoption.']
    (reports / 'report.md').write_text('\n'.join(lines) + '\n')
    return gate


def run_review(reports=REPORTS, artifacts=ARTIFACTS, *, plan=None, template=None):
    plan = load_protocol() if plan is None else plan
    train, holdout = source_partitions(plan)
    if template is None:
        template = clone(joblib.load(ROOT / plan['base_model_path']))
        if template.named_steps['classifier'].get_params() != plan['base_classifier']:
            raise ValueError('Incumbent classifier settings changed')
    reports, artifacts = Path(reports), Path(artifacts)
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    (reports / 'frozen_protocol.json').write_bytes(PROTOCOL.read_bytes())
    folds = []
    with threadpool_limits(limits=1):
        for scheme, design in plan['outer_designs'].items():
            by_site = scheme == 'held_out_site'
            outer = evaluation_folds(train, by_site=by_site, n_splits=design['folds'],
                                     split_seed=design['seed'], forbidden_ids=holdout.index)
            for number, (fit, val) in enumerate(outer, 1):
                print(f'{scheme} fold {number}/{len(outer)}: fitting nested calibration paths', flush=True)
                result = run_outer(train.iloc[fit], train.iloc[val], plan,
                                   artifacts / scheme / f'fold_{number}', by_site=by_site,
                                   outer_number=number, template=template, forbidden_ids=holdout.index)
                result.update(scheme=scheme, outer_fold=number)
                folds.append(result)
                print(f"  frozen method={result['selected_method']}; threshold={result['selected_threshold']:.2f}", flush=True)
    gate = write_reports(folds, reports, plan)
    compact = [{key: value for key, value in fold.items()
                if key not in ('predictions', 'method_predictions', 'metrics')} for fold in folds]
    result = {'protocol_sha256': digest(PROTOCOL), 'training_ids': train.index.tolist(),
              'forbidden_holdout_ids': holdout.index.tolist(), 'folds': compact,
              'holdout_scored': False, 'external_read': False, 'deployment_changed': False,
              'decision': gate, 'source_sha256': digest(__file__),
              'versions': {name: importlib.metadata.version(name) for name in
                           ('scikit-learn', 'numpy', 'pandas', 'scipy', 'joblib')}}
    save_json(reports / 'results.json', result)
    print(json.dumps(gate, indent=2), flush=True)
    return result


if __name__ == '__main__':
    run_review()
