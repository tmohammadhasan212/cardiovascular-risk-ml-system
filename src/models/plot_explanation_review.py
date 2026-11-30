"""Scientific SHAP beeswarm, full waterfall and stability/importance figures."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.models.explanation_review import FEATURES, REPORTS, load_protocol
from src.models.missingness_study import source_partitions


def plot(reports=REPORTS):
    train, _ = source_partitions(load_protocol())
    values = pd.read_csv(reports / 'attributions.csv', float_precision='round_trip')
    baseline = values[(values.background_seed == 42) & (values.explanation_seed == 42) & (values.nsamples == 256)]
    matrix = baseline.pivot(index='record_id', columns='feature', values='attribution').loc[:, FEATURES].sort_index()
    diagnostics = pd.read_csv(reports / 'diagnostics.csv', float_precision='round_trip')
    reference = diagnostics[(diagnostics.background_seed == 42) & (diagnostics.explanation_seed == 42)
                            & (diagnostics.nsamples == 256)].set_index('record_id').loc[matrix.index]
    explanation = shap.Explanation(values=matrix.to_numpy(), base_values=reference.base_value.to_numpy(),
                                   data=train.loc[matrix.index, FEATURES].to_numpy(), feature_names=FEATURES)
    state = np.random.get_state()
    try:
        np.random.seed(42)
        shap.plots.beeswarm(explanation, max_display=13, show=False, plot_size=(11, 8))
    finally:
        np.random.set_state(state)
    fig = plt.gcf()
    fig.suptitle('Grouped SHAP: balanced held-out-center audit panel', fontsize=14, y=.99)
    fig.text(.5, .015, '32 selected cases, four fitted models/references; encoded-column contributions summed by measurement.\nColor shows within-feature values/codes; missing values are gray. These are model associations.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .95))
    fig.savefig(reports / 'beeswarm.png', dpi=180)
    plt.close(fig)

    shap.plots.waterfall(explanation[0], max_display=13, show=False)
    fig = plt.gcf()
    fig.set_size_inches(11, 9)
    fig.suptitle(f'All-feature reconstruction: {matrix.index[0]}', fontsize=14, y=.995)
    fig.text(.5, .015, 'Reference + all 13 grouped contributions = unrounded positive-class model output.\nBase is training-only; this is neither calibrated personal probability nor a causal effect.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .95))
    fig.savefig(reports / 'waterfall.png', dpi=180)
    plt.close(fig)

    pairs = pd.read_csv(reports / 'stability_pairs.csv')
    cases = pd.read_csv(reports / 'stability_cases.csv')
    importance = pd.read_csv(reports / 'shap_panel_importance.csv')
    permutation = pd.read_csv(reports / 'permutation_summary.csv')
    shap_mean = importance.groupby('feature').absolute_attribution.mean()
    permutation_mean = permutation[permutation.metric == 'roc_auc'].groupby('feature')['mean'].mean()
    order = shap_mean.sort_values().index
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), gridspec_kw={'width_ratios': [1, 1.3, 1.3]})
    kinds = ['mask_seed_only', 'background_only', 'both_changed']
    axes[0].boxplot([pairs[pairs.comparison == kind].top3_jaccard for kind in kinds],
                    tick_labels=['Mask\nseed', 'Reference\nsample', 'Both'], showfliers=False)
    axes[0].set(title='Pairwise top-three overlap', ylabel='Jaccard overlap', ylim=(-.03, 1.03))
    axes[1].barh(order, shap_mean.loc[order], color='#0072b2')
    axes[1].set(title='SHAP audit-panel magnitude', xlabel='Mean absolute model-output contribution')
    axes[2].barh(order, permutation_mean.loc[order], color='#d55e00')
    axes[2].axvline(0, color='#555555', linewidth=1)
    axes[2].set(title='Held-out permutation importance', xlabel='Mean decrease in AUC')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Explanation sensitivity and distinct importance measures', fontsize=15)
    fig.text(.5, .02, 'Equal-center averages; SHAP panel has eight balanced cases per center, permutation uses every excluded-center case.\nDifferent estimands and score units. Shuffle/pair variation is descriptive; correlated features can substitute.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .94))
    fig.savefig(reports / 'stability_importance.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    plot()
