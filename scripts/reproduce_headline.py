"""Build/check a landing-page summary from frozen evidence, without model fitting."""

import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
META = 'models/deployed/multicenter-app-1/metadata.json'
INTERVALS = 'data/reports/statistical_review_v1/conditional_metric_intervals.csv'
REPEATS = 'data/reports/evaluation_review_v1/repeat_metrics.csv'
PROTOCOL = 'data/reports/statistical_review_v1/frozen_protocol.json'
SOURCES = [META, INTERVALS, REPEATS, PROTOCOL]
START, END = '<!-- headline:start -->', '<!-- headline:end -->'


def rows(name):
    with (ROOT / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def one(data, **keys):
    selected = [r for r in data if all(r[k] == v for k, v in keys.items())]
    if len(selected) != 1:
        raise ValueError(f'Expected exactly one saved row for {keys}; found {len(selected)}')
    return selected[0]


def table(prefix=''):
    meta = json.loads((ROOT / META).read_text())
    intervals, repeats = rows(INTERVALS), rows(REPEATS)
    protocol = json.loads((ROOT / PROTOCOL).read_text())
    if protocol['bootstrap']['resamples'] != 2000 or protocol['bootstrap']['strata'] != ['site', 'target'] or len(protocol['seeds']) != 3:
        raise ValueError('Resampling design changed; review headline interpretation')
    source = lambda label, path: f'[{label}]({prefix}{path})'
    lines = [f"**Data:** {meta['raw_samples']} raw / {meta['eligible_samples']} eligible records, "
             f"{meta['sites']} centers; {meta['training_samples']} training / "
             f"{meta['test_samples']} reused holdout. " + source('Release metadata', META) + '.', '',
             '| Population / procedure | Metric | Saved estimate | Uncertainty / source |',
             '| --- | --- | ---: | --- |']
    for metric, display in [('accuracy', 'Accuracy'), ('roc_auc', 'ROC-AUC')]:
        value = meta['test_metrics'][metric]
        lines.append(f'| Reused holdout / deployed AdaBoost | {display} | {value:.4f} | No interval claimed; '+source('metadata', META)+' |')
    for scheme, design in [('stratified_split', 'Source mixture'), ('held_out_site', 'Excluded center')]:
        r = one(intervals, scheme=scheme, family='Logistic Regression', metric='roc_auc')
        if r['scope'] != 'conditional_fixed_prediction_case_resampling' or float(r['confidence_level']) != .95:
            raise ValueError('Interval scope/confidence changed; review headline interpretation')
        lines.append(f"| {design} / nested logistic family | ROC-AUC | {float(r['estimate']):.4f} | "
                     f"95% conditional [{float(r['ci_low']):.4f}, {float(r['ci_high']):.4f}]; "+source('intervals', INTERVALS)+' |')
    dummy = [float(r['mean_outer_roc_auc']) for r in repeats if r['stage'] == 'dummy']
    if len(dummy) != 6 or any(v != .5 for v in dummy):
        raise ValueError('Dummy baseline changed; review headline interpretation')
    lines += ['| Both nested designs / fitted dummy prior | ROC-AUC | '+f'{sum(dummy)/len(dummy):.4f}'+' | '+source('repeat metrics', REPEATS)+' |', '',
              'Intervals above use 2,000 paired, center/target-stratified case resamples of',
              'fixed outer predictions, averaging folds then three repeats. They do not',
              'include model refitting or uncertainty about future centers. The logistic',
              'family is an illustrative reference, not a promoted deployment winner.']
    return '\n'.join(lines)+'\n'


def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    intervals = rows(INTERVALS)
    families = ['Logistic Regression', 'Support Vector Machine', 'AdaBoost',
                'K-Nearest Neighbors', 'Random Forest', 'Gradient Boosting', 'Decision Tree', 'Dummy prior']
    labels = ['Logistic regression', 'SVM', 'AdaBoost', 'KNN', 'Random forest', 'Gradient boosting', 'Decision tree', 'Dummy prior']
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
        for ax, scheme, title, color in zip(axes, ['stratified_split', 'held_out_site'],
                                          ['Source mixture', 'Excluded source center'], ['#126782', '#805336']):
            selected = [one(intervals, scheme=scheme, family=f, metric='roc_auc') for f in families]
            point = [float(r['estimate']) for r in selected]
            error = [[v-float(r['ci_low']) for v,r in zip(point, selected)],
                     [float(r['ci_high'])-v for v,r in zip(point, selected)]]
            ax.errorbar(point, range(len(families)), xerr=error, fmt='o', color=color, capsize=3)
            ax.set(title=title, xlabel='ROC-AUC', xlim=(.45, .96), yticks=range(len(labels)), yticklabels=labels)
            ax.axvline(.5, color='#9ca3af', linestyle=':', linewidth=1)
            ax.grid(axis='x', alpha=.2)
            ax.spines[['top', 'right']].set_visible(False)
        axes[0].invert_yaxis()
        fig.suptitle('Nested family procedures: fixed-prediction conditional 95% intervals', fontsize=12)
        fig.tight_layout()
        output = BytesIO()
        fig.savefig(output, format='png', dpi=150, metadata={'Software': 'cardio-headline-v1'})
        plt.close(fig)
        return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Fail if any generated content differs')
    parser.add_argument('--output-dir', type=Path, default=ROOT / '.ci-output/headline')
    args = parser.parse_args()
    started = time.perf_counter()
    source_hashes = [{'path': p, 'sha256': hashlib.sha256((ROOT/p).read_bytes()).hexdigest()} for p in SOURCES]
    readme = (ROOT / 'README.md').read_text()
    if readme.count(START) != 1 or readme.count(END) != 1:
        raise ValueError('README must contain exactly one headline marker pair')
    before, remainder = readme.split(START)
    _, after = remainder.split(END)
    figure_path = ROOT / 'docs/assets/family_auc.png'
    manifest_path = ROOT / 'docs/assets/family_auc.json'
    if args.check:
        if not figure_path.exists() or not manifest_path.exists():
            raise SystemExit('Missing generated figure/manifest; run make reproduce-headline')
        image_bytes = figure_path.read_bytes()
    else:
        image_bytes = figure()
    figure_manifest = {'sources': source_hashes, 'figure_sha256': hashlib.sha256(image_bytes).hexdigest(),
                       'scope': 'Saved family-procedure AUC points and conditional intervals; source and image integrity, not cross-platform pixel equivalence'}
    outputs = {ROOT / 'README.md': (before+START+'\n'+table()+END+after).encode(),
               ROOT / 'docs/headline_results.md': ('# Headline results from saved artifacts\n\n'+table('../')).encode(),
               figure_path: image_bytes,
               manifest_path: (json.dumps(figure_manifest, indent=2)+'\n').encode()}
    drift = [str(p.relative_to(ROOT)) for p, content in outputs.items() if not p.exists() or p.read_bytes() != content]
    if args.check and drift:
        raise SystemExit('Headline drift detected: '+', '.join(drift)+'; run make reproduce-headline and review the evidence.')
    if not args.check:
        for path, content in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists() or path.read_bytes() != content:
                path.write_bytes(content)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    evidence = {'status': 'passed', 'mode': 'check' if args.check else 'rebuild',
                'elapsed_seconds': round(time.perf_counter()-started, 3), 'model_fitting': False,
                'new_holdout_scoring': False, 'sources': source_hashes}
    (args.output_dir/'validation.json').write_text(json.dumps(evidence, indent=2)+'\n')
    print(f"Headline {'check' if args.check else 'rebuild'} passed in {evidence['elapsed_seconds']}s; no fitting or new scoring.")


if __name__ == '__main__':
    main()
