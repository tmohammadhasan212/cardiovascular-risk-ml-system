"""Nested source-only feature engineering, reoptimized and fixed-model ablations."""

import importlib.metadata
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.config import settings
from src.data.preprocessing import build_preprocessor
from src.features.engineering import ClinicalFeatureEngineer
from src.models.evaluation_review import evaluation_folds, evaluate_pipeline, METRICS
from src.models.missingness_study import ROOT, digest, source_partitions
from src.models.selection import candidate_specs, rank_candidates, tune_candidates

PROTOCOL = ROOT / 'experiments/feature_engineering_review_v1.json'
REPORTS = ROOT / 'data/reports/feature_engineering_review_v1'
ARTIFACTS = ROOT / 'models/feature_engineering_review_v1'


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def load_protocol():
    plan = json.loads(PROTOCOL.read_text())
    for key in ['source_cohort', 'source_partition_report', 'active_model']:
        if digest(ROOT / plan[key]) != plan[key + '_sha256']:
            raise ValueError(f'Pinned study input changed: {key}')
    for path, expected in plan['preserved_files'].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f'Protected historical artifact changed: {path}')
    return plan


def variant_pipeline(template, features, memory=None):
    if not features:
        return clone(template).set_params(memory=memory)
    numeric = settings.NUMERICAL_FEATURES + [f for f in features if f != 'age_risk_flag']
    categorical = settings.CATEGORICAL_FEATURES + (['age_risk_flag'] if 'age_risk_flag' in features else [])
    return Pipeline([
        ('engineer', ClinicalFeatureEngineer(engineered_features=tuple(features))),
        ('preprocessor', build_preprocessor(numerical_features=numeric, categorical_features=categorical)),
        ('classifier', clone(template.named_steps['classifier'])),
    ], memory=memory)


def specs_for_variant(plan, features, memory=None):
    return {name: (variant_pipeline(pipeline, features, memory), plan['model_grids'][name])
            for name, (pipeline, _) in candidate_specs().items()}


def choose_variant(selections, order):
    scores = {name: record['model_comparison'][record['selected_model']]['cv_roc_auc_mean']
              for name, record in selections.items()}
    if set(scores) != set(order) or not np.isfinite(list(scores.values())).all():
        raise ValueError('Complete finite inner variant scores required')
    best = max(scores.values())
    return next(name for name in order if scores[name] >= best - 1e-12)


def run_outer(source, validation, plan, directory, *, by_site, outer_number,
              forbidden_ids=(), spec_factory=specs_for_variant, reference_template=None):
    forbidden = set(forbidden_ids) | set(validation.index)
    inner = evaluation_folds(source, by_site=by_site, n_splits=3,
                             split_seed=10000 + outer_number, forbidden_ids=forbidden)
    if reference_template is None:
        reference_template = joblib.load(ROOT / plan['active_model'])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fitted, fixed, decisions = {}, {}, {}
    X, y = source[settings.ALL_FEATURE_COLUMNS], source.target
    with TemporaryDirectory(prefix='cardio-feature-cache-') as cache:
        for variant in plan['variant_order']:
            extras = plan['variants'][variant]
            models, selection = tune_candidates(source, inner, spec_factory(plan, extras, cache))
            chosen = selection['selected_model']
            fitted[variant] = models[chosen].set_params(memory=None)
            fixed[variant] = variant_pipeline(reference_template, extras, cache).fit(X, y).set_params(memory=None)
            decisions[variant] = selection
            print(f"  {variant}: selected {chosen}", flush=True)
        chosen_variant = choose_variant(decisions, plan['variant_order'])
        decision = {'protocol_sha256': digest(PROTOCOL), 'training_ids': source.index.tolist(),
                    'inner_selections': decisions, 'joint_selected_variant': chosen_variant}
        save_json(directory / 'selection.json', decision)
        joblib.dump({'selected': fitted, 'fixed': fixed}, directory / 'bundle.joblib')
    hashes = {name: digest(directory / name) for name in ['selection.json', 'bundle.joblib']}
    # No validation predictions before all variants, choices and models are frozen.
    evaluations = {}
    for track, models in [('selected', fitted), ('fixed', fixed)]:
        for variant, model in models.items():
            evaluations[f'{track}/{variant}'] = evaluate_pipeline(model, validation)
    evaluations['joint_selected'] = evaluations[f'selected/{chosen_variant}']
    if any(digest(directory / path) != expected for path, expected in hashes.items()):
        raise ValueError('Frozen feature decision/models changed during evaluation')
    return {'training_ids': source.index.tolist(), 'validation_ids': validation.index.tolist(),
            'joint_selected_variant': chosen_variant,
            'selected_families': {name: row['selected_model'] for name, row in decisions.items()},
            'frozen_hashes': hashes, 'evaluations': evaluations}


def gate(summary, plan):
    limits = plan['primary_gate']
    rows = []
    if set(summary.scheme) != set(plan['outer_designs']):
        raise ValueError('Both prescribed outer designs required')
    for scheme, sub in summary.groupby('scheme', sort=True):
        values = sub.set_index('stage')
        raw, chosen = values.loc['selected/raw'], values.loc['joint_selected']
        delta = {m: float(chosen[m] - raw[m]) for m in ['balanced_accuracy', 'roc_auc', 'log_loss']}
        passed = (delta['balanced_accuracy'] >= limits['minimum_balanced_accuracy_gain']
                  and delta['roc_auc'] >= -limits['maximum_auc_loss']
                  and delta['log_loss'] <= limits['maximum_log_loss_increase'])
        rows.append({'scheme': scheme, 'joint_minus_raw': delta, 'passed': bool(passed)})
    return {'passed': all(row['passed'] for row in rows), 'designs': rows,
            'deployment_changed': False, 'clinical_validity_established': False}


def tables(folds, plan):
    rows, predictions = [], []
    for fold in folds:
        context = {'scheme': fold['scheme'], 'outer_fold': fold['outer_fold']}
        for stage, value in fold['evaluations'].items():
            score = value['metrics']
            rows.append({**context, 'stage': stage, **{m: score[m] for m in METRICS}, **score['confusion_matrix']})
            predictions.extend({**context, 'stage': stage, **p} for p in value['predictions'])
    metrics_frame, pred = pd.DataFrame(rows), pd.DataFrame(predictions)
    summary = metrics_frame.groupby(['scheme','stage'])[METRICS].mean().reset_index()
    sd = metrics_frame.groupby(['scheme','stage'])[METRICS].std(ddof=0).reset_index()
    contrasts = []
    for fold in folds:
        values = fold['evaluations']
        for track in ['selected','fixed']:
            full = values[f'{track}/all_engineered']['metrics']
            for variant in plan['variant_order']:
                if variant == 'all_engineered':
                    continue
                baseline = values[f'{track}/{variant}']['metrics']
                contrasts.append({'scheme': fold['scheme'], 'outer_fold': fold['outer_fold'],
                                  'track': track, 'contrast': f'all_engineered_minus_{variant}',
                                  **{m: full[m] - baseline[m] for m in METRICS}})
    return metrics_frame, pred, summary, sd, pd.DataFrame(contrasts)


def write_reports(folds, plan, reports):
    metrics_frame, pred, summary, sd, contrasts = tables(folds, plan)
    for name, frame in [('outer_metrics',metrics_frame),('predictions',pred),('summary',summary),
                        ('fold_sd',sd),('paired_contrasts',contrasts)]:
        frame.to_csv(reports/f'{name}.csv',index=False)
    effects = contrasts.groupby(['scheme','track','contrast'])[METRICS].mean().reset_index()
    effects.to_csv(reports/'contrast_summary.csv', index=False)
    decision = gate(summary, plan)
    save_json(reports/'decision.json',decision)
    frequency = pd.DataFrame([{'scheme':f['scheme'],'outer_fold':f['outer_fold'],
                               'selected_variant':f['joint_selected_variant']} for f in folds])
    frequency.to_csv(reports/'variant_selection.csv',index=False)
    lines = ['# Nested feature-engineering and ablation study', '',
             'All metrics concern the 734 historical source-training cases; no new holdout/external scoring or deployment replacement.', '',
             '| Design | Stage | AUC | Balanced accuracy | Accuracy | Brier |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for row in summary.to_dict('records'):
        lines.append(f"| {row['scheme']} | {row['stage']} | {row['roc_auc']:.4f} | {row['balanced_accuracy']:.4f} | {row['accuracy']:.4f} | {row['brier_score']:.4f} |")
    lines += ['', f"Predeclared joint-selection improvement gate: **{'passed' if decision['passed'] else 'failed'}**.", '',
              'Selected track retunes/reselects among seven families for each variant; fixed track holds incumbent AdaBoost parameters fixed. Full-minus-ablated differences measure conditional procedure/representation effects, not causal physiology. Joint variant choice uses inner AUC only, not this outer table.',
              'Six variants use identical inner memberships, four frozen configurations per family, native decisions and training-only transformations. Formulas add deterministic representations, not new measurements. Missing derived parents remain missing before fold-fitted imputation.',
              'Only four centers and one split/estimator seed are used. Fold SD and paired differences are descriptive, not independent confidence intervals or superiority tests. Existing formulas, configuration and research history informed this exploratory study.',
              'There is no calibration or threshold tuning. Both designs must gain at least 0.005 balanced accuracy, lose no more than 0.01 AUC and increase log loss no more than 0.02 for the predeclared gate. A passed historical gate alone still cannot justify clinical validation or automatic release promotion.']
    (reports/'report.md').write_text('\n'.join(lines)+'\n')
    return decision


def run_review(reports=REPORTS, artifacts=ARTIFACTS, *, plan=None, spec_factory=specs_for_variant,
               reference_template=None):
    plan = load_protocol() if plan is None else plan
    train, holdout = source_partitions(plan)
    reports, artifacts = Path(reports), Path(artifacts)
    reports.mkdir(parents=True,exist_ok=True)
    artifacts.mkdir(parents=True,exist_ok=True)
    (reports/'frozen_protocol.json').write_bytes(PROTOCOL.read_bytes())
    folds = []
    with threadpool_limits(limits=1):
        for scheme, design in plan['outer_designs'].items():
            by_site = scheme == 'held_out_site'
            outer = evaluation_folds(train,by_site=by_site,n_splits=design['folds'],split_seed=design['seed'],forbidden_ids=holdout.index)
            for i,(fit,val) in enumerate(outer,1):
                print(f'{scheme} outer fold {i}/{len(outer)}',flush=True)
                result = run_outer(train.iloc[fit],train.iloc[val],plan,artifacts/scheme/f'fold_{i}',
                                   by_site=by_site,outer_number=i,forbidden_ids=holdout.index,
                                   spec_factory=spec_factory,reference_template=reference_template)
                result.update(scheme=scheme,outer_fold=i)
                folds.append(result)
                print(f"  frozen joint variant: {result['joint_selected_variant']}",flush=True)
    decision = write_reports(folds,plan,reports)
    result = {'protocol_sha256':digest(PROTOCOL),'training_ids':train.index.tolist(),
              'forbidden_holdout_ids':holdout.index.tolist(),
              'folds':[{k:v for k,v in f.items() if k!='evaluations'} for f in folds],
              'decision':decision,'holdout_scored':False,'external_used':False,'deployment_changed':False,
              'source_hashes':{name:digest(ROOT/name) for name in ['src/features/engineering.py','src/models/feature_engineering_review.py']},
              'versions':{name:importlib.metadata.version(name) for name in ['scikit-learn','numpy','pandas','joblib']}}
    save_json(reports/'results.json',result)
    print(json.dumps(decision,indent=2),flush=True)
    return result


if __name__ == '__main__':
    run_review()
