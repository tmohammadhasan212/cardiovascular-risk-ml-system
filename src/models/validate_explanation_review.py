"""Replay source-only explanations/permutations and verify exact audit memberships."""

import json
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

from src.config import settings
from src.data.multicenter import model_xy
from src.models import explanation_review as study
from src.models.evaluation_integrity import recorded_folds, validate_cv
from src.models.interpret import ModelExplainer
from src.models.missingness_study import ROOT, digest, source_partitions


def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip')


def validate(reports=study.REPORTS):
    plan = study.load_protocol()
    train, holdout = source_partitions(plan)
    result = json.loads((reports / 'results.json').read_text())
    assert result['protocol_sha256'] == digest(study.PROTOCOL) == digest(reports / 'frozen_protocol.json')
    assert result['source_sha256'] == digest(study.__file__)
    assert result['interpret_source_sha256'] == digest(ROOT / 'src/models/interpret.py')
    assert not result['holdout_scored'] and not result['external_read'] and not result['model_changed']
    validate_cv(train, recorded_folds(train, result['folds'], 'training_ids'),
                by_site=True, forbidden_ids=holdout.index)
    attrs = read_csv(reports / 'attributions.csv')
    diag = read_csv(reports / 'diagnostics.csv')
    perm = read_csv(reports / 'permutation_repeats.csv')
    assert len(attrs) == 4160 and len(diag) == 320 and len(perm) == 2080
    assert not attrs.duplicated(['record_id','background_seed','explanation_seed','nsamples','feature']).any()
    assert np.isfinite(attrs.attribution).all() and np.isfinite(diag.residual).all()
    replayed_cases = 0
    with threadpool_limits(limits=1):
        for fold in result['folds']:
            source, validation = train.loc[fold['training_ids']], train.loc[fold['validation_ids']]
            panel = study.audit_panel(validation)
            assert panel.index.tolist() == fold['panel_ids']
            assert not set(panel.index) & set(source.index)
            assert len(panel) == 8 and panel.target.value_counts().to_dict() == {0:4, 1:4}
            for seed, ids in fold['background_ids_by_seed'].items():
                assert ids == shap.sample(source, 30, random_state=int(seed)).index.tolist()
                assert set(ids) <= set(source.index) and not set(ids) & set(validation.index)
            assert digest(ROOT / fold['model_path']) == fold['model_sha256']
            pipeline = joblib.load(ROOT / fold['model_path'])['raw']
            imputer = pipeline.named_steps['preprocessor'].named_transformers_['num'].named_steps['imputer']
            np.testing.assert_array_equal(imputer.statistics_, source[settings.NUMERICAL_FEATURES].median().fillna(0))
            X, y = model_xy(validation)
            panel_X, _ = model_xy(panel)
            source_X, _ = model_xy(source)
            scores = pipeline.predict_proba(panel_X)[:,1]
            expected_configs = {(bg,seed,256) for bg in plan['background_seeds'] for seed in plan['explanation_seeds']} | {(42,42,512)}
            records = diag[diag.site == fold['site']]
            assert set(zip(records.background_seed, records.explanation_seed, records.nsamples)) == expected_configs
            for (bg,seed,budget), sub in records.groupby(['background_seed','explanation_seed','nsamples']):
                assert set(sub.record_id) == set(panel.index) and len(sub) == 8
                matrix = attrs[(attrs.site == fold['site']) & (attrs.background_seed == bg)
                               & (attrs.explanation_seed == seed) & (attrs.nsamples == budget)]
                assert set(matrix.feature) == set(study.FEATURES)
                grouped = matrix.pivot(index='record_id',columns='feature',values='attribution').loc[panel.index,study.FEATURES]
                ordered = sub.set_index('record_id').loc[panel.index]
                np.testing.assert_array_equal(ordered.target, panel.target)
                np.testing.assert_allclose(ordered.model_score, scores, atol=1e-15, rtol=0)
                residual = ordered.base_value + grouped.sum(axis=1) - scores
                np.testing.assert_allclose(residual, ordered.residual, atol=1e-15, rtol=0)
                assert residual.abs().max() < 1e-6
                # Full baseline replay in each center; exact stored values, no model refitting.
                if (bg,seed,budget) == (42,42,256):
                    explainer = ModelExplainer(pipeline, source_X, probability_space=True)
                    replay = explainer.explain_frame(panel_X)
                    np.testing.assert_allclose(grouped, replay['values'], atol=1e-14, rtol=0)
                    replayed_cases += len(panel)
            actual = permutation_importance(pipeline, X, y, n_repeats=20, random_state=42,
                                            n_jobs=1, scoring=['roc_auc','neg_brier_score'])
            for metric, values in actual.items():
                for i, name in enumerate(study.FEATURES):
                    group = perm[(perm.site==fold['site']) & (perm.metric==metric) & (perm.feature==name)].sort_values('repeat')
                    assert group['repeat'].tolist() == list(range(1,21))
                    np.testing.assert_allclose(group.importance, values.importances[i], atol=1e-14, rtol=0)
    pairs, cases = study.stability_tables(attrs.to_dict('records'))
    for filename, expected in [('stability_pairs',pairs),('stability_cases',cases)]:
        pd.testing.assert_frame_equal(read_csv(reports/f'{filename}.csv'), expected,
                                      check_dtype=False, check_exact=False, atol=1e-12, rtol=0)
    # Recompute the plotted summaries and cross-method comparisons from raw rows.
    perm_summary = perm.groupby(['site','feature','metric']).importance.agg(['mean','std']).reset_index()
    pd.testing.assert_frame_equal(read_csv(reports/'permutation_summary.csv'), perm_summary,
                                  check_exact=False, atol=1e-12, rtol=0)
    baseline = attrs[(attrs.background_seed==42) & (attrs.explanation_seed==42) & (attrs.nsamples==256)].copy()
    baseline['absolute_attribution'] = baseline.attribution.abs()
    importance = baseline.groupby(['site','feature']).absolute_attribution.mean().reset_index()
    pd.testing.assert_frame_equal(read_csv(reports/'shap_panel_importance.csv'), importance,
                                  check_exact=False, atol=1e-12, rtol=0)
    rankings = []
    for site, group in importance.groupby('site', sort=True):
        for metric in ['roc_auc','neg_brier_score']:
            other = perm_summary[(perm_summary.site==site) & (perm_summary.metric==metric)].set_index('feature')
            rho = study.spearmanr(group.set_index('feature').loc[study.FEATURES].absolute_attribution,
                                  other.loc[study.FEATURES]['mean']).statistic
            rankings.append({'site':site,'metric':metric,'rank_spearman':float(rho)})
    pd.testing.assert_frame_equal(read_csv(reports/'ranking_comparison.csv'), pd.DataFrame(rankings),
                                  check_exact=False, atol=1e-12, rtol=0)
    summary = json.loads((reports/'summary.json').read_text())
    assert summary['panel_cases'] == len(cases) == 32
    assert summary['explanation_runs'] == len(diag)
    assert summary['maximum_additivity_residual'] == diag.residual.abs().max()
    assert summary['median_case_top3_jaccard'] == cases.median_top3_jaccard.median()
    assert summary['flag_low_top3_overlap'] == int(cases.flag_low_top3_overlap.sum())
    assert summary['flag_direction_changes'] == int(cases.flag_direction_changes.sum())
    assert summary['median_case_signed_agreement'] == cases.signed_agreement.median()
    for repeat in result['reproducibility']:
        if 'comparison' not in repeat:
            assert repeat['exact_values_reproduced'] and repeat['numpy_rng_restored']
    source_names = ['src/models/interpret.py','src/models/predict.py','src/models/release.py','src/models/explanation_review.py',
                    'src/models/plot_explanation_review.py','src/models/validate_explanation_review.py',
                    'tests/test_explanation_review.py']
    evidence = {'status':'passed','held_out_center_folds':4,'training_cases':734,
                'balanced_panel_cases':32,'all_explanations_checked':320,
                'grouped_attributions_checked':4160,'baseline_shap_cases_replayed':replayed_cases,
                'permutation_drops_replayed':2080,'stability_pairs_recomputed':len(pairs),
                'protected_historical_files_unchanged':len(plan['preserved_files']),
                'holdout_scored':False,'external_scored':False,'model_changed':False,
                'maximum_additivity_residual':summary['maximum_additivity_residual'],
                'source_hashes':{name:digest(ROOT/name) for name in source_names}}
    study.save_json(reports/'validation.json',evidence)
    print(json.dumps(evidence,indent=2))
    return evidence


if __name__ == '__main__':
    validate()
