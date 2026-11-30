"""Fixed, source-only held-out-center SHAP validity/stability and permutation audit."""

from itertools import combinations
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

from src.config import settings
from src.data.multicenter import model_xy
from src.models.evaluation_integrity import recorded_folds, validate_cv
from src.models.interpret import ModelExplainer
from src.models.missingness_study import ROOT, digest, source_partitions

PROTOCOL = ROOT / 'experiments/explanation_review_v1.json'
REPORTS = ROOT / 'data/reports/explanation_review_v1'
FEATURES = settings.ALL_FEATURE_COLUMNS


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_protocol():
    plan = json.loads(PROTOCOL.read_text())
    for key in ('source_cohort', 'source_partition_report', 'parent_results'):
        if digest(ROOT / plan[key]) != plan[key + '_sha256']:
            raise ValueError(f'Pinned audit input changed: {key}')
    for name, expected in plan['preserved_files'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Protected historical artifact changed: {name}')
    return plan


def audit_panel(validation):
    parts = []
    for target in (0, 1):
        group = validation[validation.target == target]
        if len(group) < 4:
            raise ValueError('Four cases of each class required for the balanced audit panel')
        parts.append(group.sample(4, random_state=42))
    return pd.concat(parts).sort_index()


def top3(values):
    # Stable feature-name tie ordering.
    return set(sorted(range(len(FEATURES)), key=lambda i: (-abs(values[i]), FEATURES[i]))[:3])


def pair_metrics(a, b):
    a, b = np.asarray(a), np.asarray(b)
    left, right = top3(a), top3(b)
    important = np.abs(a) >= .005
    sign_a = np.where(np.abs(a) < .0001, 0, np.sign(a))
    sign_b = np.where(np.abs(b) < .0001, 0, np.sign(b))
    rank = spearmanr(np.abs(a), np.abs(b)).statistic
    return {'top3_jaccard': len(left & right) / len(left | right),
            'absolute_rank_spearman': float(rank) if np.isfinite(rank) else None,
            'mean_absolute_change': float(np.abs(a - b).mean()),
            'max_absolute_change': float(np.abs(a - b).max()),
            'signed_comparisons': int(important.sum()),
            'signed_matches': int((sign_a[important] == sign_b[important]).sum())}


def stability_tables(attributions):
    data = pd.DataFrame(attributions)
    baseline = data[data.nsamples == 256]
    rows = []
    for rid, group in baseline.groupby('record_id', sort=True):
        runs = []
        for (bg, seed), run in group.groupby(['background_seed', 'explanation_seed'], sort=True):
            runs.append((int(bg), int(seed), run.set_index('feature').loc[FEATURES].attribution.to_numpy()))
        for a, b in combinations(runs, 2):
            kind = 'mask_seed_only' if a[0] == b[0] else 'background_only' if a[1] == b[1] else 'both_changed'
            rows.append({'record_id': rid, 'site': group.site.iloc[0], 'comparison': kind,
                         'background_a': a[0], 'seed_a': a[1], 'background_b': b[0], 'seed_b': b[1],
                         **pair_metrics(a[2], b[2])})
    cases = []
    pairs = pd.DataFrame(rows)
    for rid, group in pairs.groupby('record_id', sort=True):
        denominator = int(group.signed_comparisons.sum())
        sign_agreement = float(group.signed_matches.sum() / denominator) if denominator else None
        jaccard = float(group.top3_jaccard.median())
        cases.append({'record_id': rid, 'site': group.site.iloc[0],
                      'median_top3_jaccard': jaccard,
                      'mean_absolute_rank_spearman': float(group.absolute_rank_spearman.mean()),
                      'mean_absolute_change': float(group.mean_absolute_change.mean()),
                      'max_absolute_change': float(group.max_absolute_change.max()),
                      'signed_comparisons': denominator, 'signed_agreement': sign_agreement,
                      'flag_low_top3_overlap': jaccard < .5,
                      'flag_direction_changes': sign_agreement is not None and sign_agreement < .9})
    return pairs, pd.DataFrame(cases)


def run_review(reports=REPORTS):
    plan = load_protocol()
    train, holdout = source_partitions(plan)
    parent = json.loads((ROOT / plan['parent_results']).read_text())
    folds = [f for f in parent['folds'] if f['scheme'] == 'held_out_site']
    validate_cv(train, recorded_folds(train, folds, 'training_ids'), by_site=True, forbidden_ids=holdout.index)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / 'frozen_protocol.json').write_bytes(PROTOCOL.read_bytes())
    attributions, diagnostics, permutation, metadata, reproducibility = [], [], [], [], []
    with threadpool_limits(limits=1):
        for fold in folds:
            number = fold['outer_fold']
            source, validation = train.loc[fold['training_ids']], train.loc[fold['validation_ids']]
            panel = audit_panel(validation)
            site = str(validation.site.iloc[0])
            path = ROOT / f'models/calibration_review_v1/held_out_site/fold_{number}/bundle.joblib'
            if digest(path) != fold['frozen_hashes']['bundle.joblib']:
                raise ValueError('Parent saved model checksum mismatch')
            pipeline = joblib.load(path)['raw']
            X, y = model_xy(validation)
            panel_X, _ = model_xy(panel)
            source_X, _ = model_xy(source)
            baseline = None
            configs = [(bg, seed, plan['nsamples']) for bg in plan['background_seeds']
                       for seed in plan['explanation_seeds']]
            configs.append((42, 42, plan['budget_sensitivity']['nsamples']))
            for bg, seed, budget in configs:
                print(f'{site}: background={bg}, mask seed={seed}, budget={budget}', flush=True)
                explainer = ModelExplainer(pipeline, source_X, probability_space=True,
                                          background_size=plan['background_size'], background_seed=bg,
                                          explanation_seed=seed, nsamples=budget)
                values = explainer.explain_frame(panel_X)
                for i, rid in enumerate(panel.index):
                    diagnostics.append({'record_id': rid, 'site': site, 'target': int(panel.loc[rid, 'target']),
                                        'background_seed': bg, 'explanation_seed': seed, 'nsamples': budget,
                                        'base_value': values['base_value'], 'model_score': float(values['scores'][i]),
                                        'residual': float(values['residuals'][i])})
                    attributions.extend({'record_id': rid, 'site': site, 'feature': name,
                                         'background_seed': bg, 'explanation_seed': seed, 'nsamples': budget,
                                         'attribution': float(values['values'][i, j])}
                                        for j, name in enumerate(FEATURES))
                if (bg, seed, budget) == (42, 42, 256):
                    baseline = values
                    state = np.random.get_state()
                    repeated = explainer.explain_frame(panel_X)
                    after = np.random.get_state()
                    same_rng = state[0] == after[0] and np.array_equal(state[1], after[1]) and state[2:] == after[2:]
                    same_values = np.array_equal(values['values'], repeated['values'])
                    if not same_rng or not same_values:
                        raise ValueError('Explanation reproducibility/RNG state check failed')
                    reproducibility.append({'site': site, 'exact_values_reproduced': same_values,
                                            'numpy_rng_restored': same_rng})
                if (bg, seed, budget) == (42, 42, 512):
                    for i, rid in enumerate(panel.index):
                        reproducibility.append({'site': site, 'record_id': rid, 'comparison': '256_vs_512',
                                                **pair_metrics(baseline['values'][i], values['values'][i])})
            print(f'{site}: held-out-center raw-column permutation importance', flush=True)
            values = permutation_importance(pipeline, X, y, n_repeats=plan['permutation']['repeats'],
                                            random_state=42, n_jobs=1,
                                            scoring=['roc_auc', 'neg_brier_score'])
            for metric, result in values.items():
                for i, name in enumerate(FEATURES):
                    permutation.extend({'site': site, 'feature': name, 'metric': metric,
                                        'repeat': repeat + 1, 'importance': float(value)}
                                       for repeat, value in enumerate(result.importances[i]))
            metadata.append({'site': site, 'outer_fold': number, 'model_path': str(path.relative_to(ROOT)),
                             'model_sha256': digest(path), 'training_ids': source.index.tolist(),
                             'validation_ids': validation.index.tolist(), 'panel_ids': panel.index.tolist(),
                             'background_ids_by_seed': {str(seed): source_X.sample(min(30, len(source_X)), random_state=seed).index.tolist()
                                                        for seed in plan['background_seeds']}})
    attribution_frame = pd.DataFrame(attributions)
    pairs, cases = stability_tables(attributions)
    permutation_frame = pd.DataFrame(permutation)
    permutation_summary = permutation_frame.groupby(['site', 'feature', 'metric']).importance.agg(['mean', 'std']).reset_index()
    selected = attribution_frame[(attribution_frame.background_seed == 42) & (attribution_frame.explanation_seed == 42)
                                 & (attribution_frame.nsamples == 256)].copy()
    selected['absolute_attribution'] = selected.attribution.abs()
    importance = selected.groupby(['site', 'feature']).absolute_attribution.mean().reset_index()
    comparisons = []
    for site, group in importance.groupby('site', sort=True):
        for metric in ['roc_auc', 'neg_brier_score']:
            other = permutation_summary[(permutation_summary.site == site) & (permutation_summary.metric == metric)].set_index('feature')
            shap_values = group.set_index('feature').loc[FEATURES].absolute_attribution
            permutation_values = other.loc[FEATURES]['mean']
            rho = spearmanr(shap_values, permutation_values).statistic
            comparisons.append({'site': site, 'metric': metric, 'rank_spearman': float(rho) if np.isfinite(rho) else None})
    for name, frame in [('attributions', attribution_frame), ('diagnostics', pd.DataFrame(diagnostics)),
                        ('stability_pairs', pairs), ('stability_cases', cases), ('permutation_repeats', permutation_frame),
                        ('permutation_summary', permutation_summary), ('shap_panel_importance', importance),
                        ('ranking_comparison', pd.DataFrame(comparisons))]:
        frame.to_csv(reports / f'{name}.csv', index=False)
    save_json(reports / 'results.json', {'protocol_sha256': digest(PROTOCOL), 'folds': metadata,
                                       'reproducibility': reproducibility, 'source_sha256': digest(__file__),
                                       'interpret_source_sha256': digest(ROOT / 'src/models/interpret.py'),
                                       'holdout_scored': False, 'external_read': False, 'model_changed': False})
    save_json(reports / 'summary.json', {
        'panel_cases': int(cases.record_id.nunique()), 'explanation_runs': len(diagnostics),
        'maximum_additivity_residual': float(pd.DataFrame(diagnostics).residual.abs().max()),
        'median_case_top3_jaccard': float(cases.median_top3_jaccard.median()),
        'flag_low_top3_overlap': int(cases.flag_low_top3_overlap.sum()),
        'flag_direction_changes': int(cases.flag_direction_changes.sum()),
        'median_case_signed_agreement': float(cases.signed_agreement.median()),
        'case_maximum_absolute_change': float(cases.max_absolute_change.max()),
    })
    print((reports / 'summary.json').read_text(), flush=True)


if __name__ == '__main__':
    run_review()
