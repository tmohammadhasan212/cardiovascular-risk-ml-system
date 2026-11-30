"""Check published numbers against saved results without fitting or inference."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import re
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'data/reports/documentation_audit_v1'
checks = []


def read(name):
    return json.loads((ROOT / name).read_text())


def table(path, label, expected, digits=4):
    rows = [line for line in (ROOT / path).read_text().splitlines()
            if line.startswith('|') and label in line
            and len(line.split('|')[1:-1]) >= len(expected) + 1
            and all(re.fullmatch(r'[+−-]?\d+\.\d+', c.strip().replace('**', ''))
                    for c in line.split('|')[1:-1][-len(expected):])]
    assert len(rows) == 1, (path, label, rows)
    cells = [cell.strip().replace('**', '').replace('−', '-') for cell in rows[0].split('|')[1:-1]]
    actual = cells[-len(expected):]
    wanted = [f'{v:.{digits}f}' for v in expected]
    assert actual == wanted, (path, label, actual, wanted)
    checks.append({'document': path, 'row': label, 'numeric_cells': len(expected)})


def selected(frame, **keys):
    for key, value in keys.items():
        frame = frame[frame[key] == value]
    assert len(frame) == 1, keys
    return frame.iloc[0]


def verify_tables():
    schemes = {'Source mixture': 'stratified_split', 'Excluded center': 'held_out_site'}
    for folder, doc, stages, columns in [
        ('diagnostic_feature_review_v1', 'docs/diagnostic_feature_review.md',
         {v: 'selected/' + v for v in ['basic_6', 'resting_ecg_7', 'exercise_11', 'full_13']},
         ['accuracy', 'balanced_accuracy', 'recall', 'specificity', 'roc_auc']),
        ('feature_engineering_review_v1', 'docs/feature_engineering_review.md',
         {'Retuned raw': 'selected/raw', 'Retuned all four': 'selected/all_engineered',
          'Inner joint selection': 'joint_selected', 'Fixed AdaBoost raw': 'fixed/raw',
          'Fixed AdaBoost all four': 'fixed/all_engineered'},
         ['balanced_accuracy', 'accuracy', 'roc_auc', 'log_loss']),
        ('calibration_review_v1', 'docs/calibration_review.md',
         {'Raw incumbent': 'raw_native', 'Fixed Sigmoid': 'sigmoid_0.5',
          'Fixed Isotonic': 'isotonic_0.5', 'Inner-selected procedure': 'selected_0.5'},
         ['brier_score', 'log_loss', 'roc_auc']),
    ]:
        frame = pd.read_csv(ROOT / 'data/reports' / folder / 'summary.csv')
        for display, scheme in schemes.items():
            for label, stage in stages.items():
                row = selected(frame, scheme=scheme, stage=stage)
                prefix = 'Excluded source center' if folder == 'calibration_review_v1' and scheme == 'held_out_site' else display
                table(doc, f'| {prefix} | {label} |', [row[c] for c in columns])
    frame = pd.read_csv(ROOT / 'data/reports/model_comparison_review_v1/family_summary.csv')
    names = {'AdaBoost': 'AdaBoost', 'Decision tree': 'Decision Tree', 'Gradient boosting': 'Gradient Boosting',
             'KNN': 'K-Nearest Neighbors', 'Logistic regression': 'Logistic Regression',
             'Random forest': 'Random Forest', 'SVM': 'Support Vector Machine', 'Dummy prior': 'Dummy prior'}
    for label, family in names.items():
        values = [selected(frame, scheme=scheme, family=family, metric=metric)['mean']
                  for scheme in schemes.values() for metric in ['roc_auc', 'balanced_accuracy']]
        table('docs/model_comparison_review.md', f'| {label} |', values)
    frame = pd.read_csv(ROOT / 'data/reports/explanation_review_v1/ranking_comparison.csv')
    for site in ['cleveland', 'hungarian', 'switzerland', 'va']:
        table('docs/explanation_review.md', f'| {site} |',
              [selected(frame, site=site, metric=m).rank_spearman for m in ['roc_auc', 'neg_brier_score']])
    frame = pd.read_csv(ROOT / 'data/reports/fairness_review_v1/group_metrics.csv', dtype={'group': str})
    for label, dimension, group in [('Sex code 0', 'sex', '0'), ('Sex code 1', 'sex', '1'),
                                    ('Age <50', 'age_band', 'under_50'), ('Age 50–59', 'age_band', '50_to_59'),
                                    ('Age >=60', 'age_band', '60_plus')]:
        rows = frame[(frame.scheme == 'held_out_site') & (frame.stage == 'fixed/raw') &
                     (frame.dimension == dimension) & (frame['group'] == group)]
        table('docs/fairness_review.md', f'| {label} |',
              [selected(rows, metric=m).estimate for m in ['recall', 'specificity', 'roc_auc']])
        row = rows.iloc[0]
        assert f'| {label} | {int(row.records)} | {int(row.positives)} | {int(row.negatives)} |' in (ROOT / 'docs/fairness_review.md').read_text()
        checks[-1]['numeric_cells'] += 3
    calibration = pd.read_csv(ROOT / 'data/reports/calibration_review_v1/summary.csv')
    outer = pd.read_csv(ROOT / 'data/reports/calibration_review_v1/outer_metrics.csv')
    for scheme, display in [('stratified_split', 'Source mixture'), ('held_out_site', 'Excluded source center')]:
        for stage, label in [('raw_native', 'Raw native'), ('sigmoid_0.5', 'Fixed Sigmoid at 0.5'),
                             ('selected_0.5', 'Selected method at 0.5'), ('selected_tuned', 'Selected + inner threshold')]:
            row = selected(calibration, scheme=scheme, stage=stage)
            counts = outer[(outer.scheme == scheme) & (outer.stage == stage)][['fp', 'fn']].sum()
            expected = f'| {display} | {label} | {row.balanced_accuracy:.4f} | {int(counts.fp)} | {int(counts.fn)} |'
            assert expected in (ROOT / 'docs/calibration_review.md').read_text(), expected
            checks.append({'document': 'docs/calibration_review.md', 'row': display + '/' + label, 'numeric_cells': 3})
    # The integrated report deliberately keeps three distinct estimands.
    report = (ROOT / 'docs/research_report.md').read_text()
    evaluation = pd.read_csv(ROOT / 'data/reports/evaluation_review_v1/stability_summary.csv')
    for scheme, label in [('stratified_split', 'stratified source mixture'), ('held_out_site', 'excluded source center')]:
        auc = selected(evaluation, scheme=scheme, stage='selected', metric='roc_auc')['mean']
        ba = selected(evaluation, scheme=scheme, stage='selected', metric='balanced_accuracy')['mean']
        assert f'| Nested selected procedure, {label} | {auc:.4f} | Balanced accuracy {ba:.4f} |' in report
        checks.append({'document': 'docs/research_report.md', 'row': label, 'numeric_cells': 2})
    meta = read('models/deployed/multicenter-app-1/metadata.json')
    metric = meta['test_metrics']
    assert f"| Active AdaBoost, historical reused 184-row holdout | {metric['roc_auc']:.4f} | Accuracy {metric['accuracy']:.4f} |" in report
    checks.append({'document': 'docs/research_report.md', 'row': 'historical active release', 'numeric_cells': 2})
    stats = pd.read_csv(ROOT / 'data/reports/statistical_review_v1/conditional_metric_intervals.csv')
    for scheme, label in [('stratified_split', 'Stratified mixture'), ('held_out_site', 'Excluded center')]:
        for metric, display in [('roc_auc', 'AUC'), ('balanced_accuracy', 'Balanced accuracy')]:
            row = selected(stats, scheme=scheme, family='Logistic Regression', metric=metric)
            expected = f'| {label} | {display} | {row.estimate:.4f} | [{row.ci_low:.4f}, {row.ci_high:.4f}] |'
            assert expected in (ROOT / 'docs/statistical_review.md').read_text(), expected
            checks.append({'document': 'docs/statistical_review.md', 'row': label + '/' + display, 'numeric_cells': 3})


def replay_reports():
    """Only formatting/aggregation of stored results; never call run/fit/predict."""
    matches = []
    with tempfile.TemporaryDirectory(prefix='cardio-doc-audit-') as temp:
        for folder, module, function in [
            ('evaluation_review_v1', 'evaluation_review', 'write_reports'),
            ('model_comparison_review_v1', 'comparison_review', 'write_reports'),
            ('statistical_review_v1', 'statistical_review', 'write_report'),
            ('calibration_review_v1', 'calibration_review', 'write_reports'),
            ('feature_engineering_review_v1', 'feature_engineering_review', 'write_reports'),
            ('missingness_error_reduction_v1', 'missingness_study', 'write_reports'),
            ('targeted_error_reduction_v1', 'targeted_study', 'write_report'),
            ('native_missingness_v1', 'native_missingness', 'write_reports'),
            ('shared_features_external_v1', 'external_validation', 'write_reports'),
        ]:
            source = ROOT / 'data/reports' / folder
            output = Path(temp) / folder
            output.mkdir()
            result = json.loads((source / 'results.json').read_text())
            mod = importlib.import_module('src.models.' + module)
            call = getattr(mod, function)
            if module == 'comparison_review':
                frames = [pd.read_csv(source / f'{n}.csv').to_dict('records')
                          for n in ['predictions', 'search_audit', 'refit_costs']]
                call(result, *frames, output)
            elif module in ['calibration_review', 'feature_engineering_review']:
                plan = json.loads((source / 'frozen_protocol.json').read_text())
                metrics = pd.read_csv(source / 'outer_metrics.csv')
                predictions = pd.read_csv(source / 'predictions.csv')
                for fold in result['folds']:
                    def local(frame):
                        return frame[(frame.scheme == fold['scheme']) &
                                     (frame.outer_fold == fold['outer_fold'])]
                    if module == 'calibration_review':
                        fold['metrics'] = local(metrics).to_dict('records')
                        fold['predictions'] = local(predictions).to_dict('records')
                        fold['method_predictions'] = local(pd.read_csv(source / 'method_predictions.csv')).to_dict('records')
                    else:
                        fold['evaluations'] = {}
                        for row in local(metrics).to_dict('records'):
                            score = {m: row[m] for m in mod.METRICS}
                            score['confusion_matrix'] = {k: int(row[k]) for k in ['tn', 'fp', 'fn', 'tp']}
                            pred = local(predictions)
                            fold['evaluations'][row['stage']] = {'metrics': score,
                                'predictions': pred[pred.stage == row['stage']].to_dict('records')}
                if module == 'calibration_review':
                    call(result['folds'], output, plan)
                else:
                    call(result['folds'], plan, output)
            else:
                call(result, output)
            assert (output / 'report.md').read_bytes() == (source / 'report.md').read_bytes(), folder
            count = 0
            for generated in output.glob('*.csv'):
                old = source / generated.name
                if old.exists():
                    pd.testing.assert_frame_equal(pd.read_csv(generated), pd.read_csv(old),
                                                  check_dtype=False, atol=1e-12, rtol=1e-12)
                    count += 1
            matches.append({'study': folder, 'report_identical': True, 'csv_tables_reproduced': count})
        mod = importlib.import_module('src.models.plot_fairness_diagnostic_reviews')
        originals = mod.FAIR_REPORTS, mod.DIAG_REPORTS
        try:
            for folder in ['fairness_review_v1', 'diagnostic_feature_review_v1']:
                output = Path(temp) / folder
                output.mkdir()
                for name in ['group_metrics.csv', 'summary.csv', 'decision.json']:
                    source = ROOT / 'data/reports' / folder / name
                    if source.exists():
                        (output / name).write_bytes(source.read_bytes())
            mod.FAIR_REPORTS = Path(temp) / 'fairness_review_v1'
            mod.DIAG_REPORTS = Path(temp) / 'diagnostic_feature_review_v1'
            mod.write_report_tables()
            for folder in ['fairness_review_v1', 'diagnostic_feature_review_v1']:
                assert (Path(temp) / folder / 'report.md').read_bytes() == (ROOT / 'data/reports' / folder / 'report.md').read_bytes()
                matches.append({'study': folder, 'report_identical': True, 'csv_tables_reproduced': 0,
                                'scope': 'Report formatting from saved CSVs; underlying fairness resampling not rerun'})
        finally:
            mod.FAIR_REPORTS, mod.DIAG_REPORTS = originals
    return matches


def main(output_dir=REPORTS):
    checks.clear()
    verify_tables()
    replay = replay_reports()
    plan = read('experiments/diagnostic_feature_review_v1.json')
    for name, expected in plan['preserved_files'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    meta = read('models/deployed/multicenter-app-1/metadata.json')
    assert [meta[k] for k in ['raw_samples', 'eligible_samples', 'training_samples', 'test_samples', 'sites']] == [920, 918, 734, 184, 4]
    assert meta['test_metrics']['confusion_matrix'] == {'tn': 64, 'fp': 18, 'fn': 13, 'tp': 89}
    assert not meta['probability_calibrated']
    docs = [ROOT / 'README.md', ROOT / 'CONTEXT.md', ROOT / 'data/README.md',
            ROOT / 'Bachelor_Final_Project_Specification.md', *sorted((ROOT / 'docs').rglob('*.md')),
            *sorted((ROOT / 'thesis').rglob('*.md')), *sorted((ROOT / 'data/reports').rglob('*.md'))]
    evidence = {'status': 'passed', 'method': 'Saved-result aggregation and exact published-table comparisons; no fitting or inference',
                'reviewed_markdown_files': len(docs), 'table_checks': checks,
                'numeric_table_cells_checked': sum(c['numeric_cells'] for c in checks),
                'generated_reports': replay, 'protected_historical_files_unchanged': len(plan['preserved_files']),
                'active_release': {k: meta[k] for k in ['model_name', 'model_version', 'raw_samples', 'eligible_samples', 'training_samples', 'test_samples', 'sites']},
                'new_holdout_or_external_scoring': False, 'model_training': False,
                'audit_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'manual_review_scope': 'Population/estimand labels, study-specific historical test counts, completion language, privacy and SHAP runtime descriptions; see report.md',
                'document_hashes': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in docs}}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'validation.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print(json.dumps({k: v for k, v in evidence.items() if k not in ['document_hashes', 'table_checks']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=REPORTS)
    main(parser.parse_args().output_dir)
