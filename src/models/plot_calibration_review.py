"""Scientific calibration/reliability and threshold plots from saved OOF data."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.calibration_review import REPORTS, METHODS

COLORS = {'raw': '#4c566a', 'sigmoid': '#0072b2', 'isotonic': '#d55e00'}
LABELS = {'raw': 'Uncalibrated', 'sigmoid': 'Sigmoid', 'isotonic': 'Isotonic'}
DESIGNS = {'stratified_split': 'Source mixture (5 folds)', 'held_out_site': 'Excluded source center (4 folds)'}


def plot(reports=REPORTS):
    bins = pd.read_csv(reports / 'reliability_bins.csv')
    scans = pd.read_csv(reports / 'threshold_analysis.csv')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), gridspec_kw={'height_ratios': [2, 1]})
    for column, (scheme, title) in enumerate(DESIGNS.items()):
        top, bottom = axes[:, column]
        top.plot([0, 1], [0, 1], '--', color='#777777', linewidth=1, label='Perfect agreement')
        for method in METHODS:
            sub = bins[(bins.scheme == scheme) & (bins.method == method) & (bins.scope == 'pooled_oof')]
            populated = sub[sub.n > 0]
            top.plot(populated.mean_score, populated.observed_fraction, marker='o',
                     color=COLORS[method], label=LABELS[method], linewidth=1.6)
            # Histogram counts retain all ten bins, including zeros.
            centers = (sub.lower + sub.upper) / 2
            shift = (METHODS.index(method) - 1) * .025
            bottom.bar(centers + shift, sub.n, width=.023, color=COLORS[method], label=LABELS[method])
        top.set(title=title, xlabel='Mean model output within bin', ylabel='Observed positive fraction',
                xlim=(-.02, 1.02), ylim=(-.02, 1.02))
        top.grid(alpha=.2)
        bottom.set(xlabel='Model-output bin', ylabel='Source case count', xlim=(-.02, 1.02))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.5, .04))
    fig.suptitle('Reliability on source-only outer predictions', fontsize=15)
    fig.text(.5, .015, '734 cases per design; distinct fitted score scales pooled; uniform bins; no confidence-interval or clinical-validity claim.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .95))
    fig.savefig(reports / 'reliability.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for column, (scheme, title) in enumerate(DESIGNS.items()):
        for method in METHODS:
            sub = scans[(scans.scheme == scheme) & (scans.method == method)]
            means = sub.groupby('threshold')[['recall', 'specificity']].mean()
            for row, metric in enumerate(['recall', 'specificity']):
                axes[row, column].plot(means.index, means[metric], color=COLORS[method],
                                       marker='.', label=LABELS[method])
        for row, metric in enumerate(['Recall', 'Specificity']):
            ax = axes[row, column]
            for threshold in [.35, .5, .65]:
                ax.axvline(threshold, color='#bbbbbb', linestyle=':', linewidth=1)
            ax.set(xlabel='Fixed research threshold', ylabel=f'Mean outer-fold {metric.lower()}',
                   xlim=(.1, .9), ylim=(-.02, 1.02))
            ax.grid(alpha=.2)
        axes[0, column].set_title(title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, .035))
    fig.suptitle('Threshold tradeoffs: descriptive outer curves', fontsize=15)
    fig.text(.5, .012, 'Thresholds are not selected from these curves; tuned decisions use inner OOF data only. No clinical action threshold is validated.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .95))
    fig.savefig(reports / 'thresholds.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    plot()
