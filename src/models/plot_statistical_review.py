"""Show different uncertainty scopes without selecting a replacement model."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.statistical_review import REPORTS


def plot_results():
    conditional = pd.read_csv(REPORTS / "conditional_pair_intervals.csv")
    tests = pd.read_csv(REPORTS / "paired_tests.csv")
    centers = pd.read_csv(REPORTS / "center_differences.csv")
    families = sorted(tests.loc[(tests.family_a == "AdaBoost") & (tests.scheme == "stratified_split"), "family_b"].unique())
    labels = {"Decision Tree": "Decision tree", "Gradient Boosting": "Gradient boost", "K-Nearest Neighbors": "KNN",
              "Logistic Regression": "Logistic", "Random Forest": "Random forest", "Support Vector Machine": "SVM"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
    for i, family in enumerate(families):
        c = conditional[(conditional.scheme == "stratified_split") & (conditional.metric == "balanced_accuracy")
                        & (conditional.family_a == "AdaBoost") & (conditional.family_b == family)].iloc[0]
        r = tests[(tests.scheme == "stratified_split") & (tests.metric == "balanced_accuracy")
                  & (tests.family_a == "AdaBoost") & (tests.family_b == family)].iloc[0]
        for offset, row, key, color, label in [(-.12, c, "effect_a_minus_b", "#64748b", "Conditional case interval"),
                                               (.12, r, "effect", "#b45309", "Approximate corrected-t interval")]:
            axes[0].hlines(i + offset, row.ci_low, row.ci_high, color=color, linewidth=2, label=label if i == 0 else None)
            axes[0].scatter(row[key], i + offset, color=color, s=25)
    axes[0].axvline(0, color="#94a3b8", linestyle="--", linewidth=1)
    axes[0].set(yticks=np.arange(len(families)), yticklabels=[labels[f] for f in families],
                xlabel="Balanced-accuracy difference: AdaBoost minus other family", title="Source mixture: two uncertainty scopes")
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=8)
    key = "held_out_site|balanced_accuracy|AdaBoost|Logistic Regression"
    rows = centers[centers.test_id == key].sort_values("site")
    axes[1].scatter(rows.seed_averaged_delta, np.arange(len(rows)), color="#475569", s=45)
    axes[1].axvline(0, color="#94a3b8", linestyle="--", linewidth=1)
    axes[1].axvline(rows.seed_averaged_delta.mean(), color="#b45309", linestyle=":", label="Mean of four centers")
    axes[1].set(yticks=np.arange(len(rows)), yticklabels=rows.site, xlabel="Balanced-accuracy difference: AdaBoost minus Logistic",
                title="Four excluded centers; 16 sign patterns")
    axes[1].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=8)
    fig.supxlabel("Unadjusted pointwise 95% intervals; Holm tests reported separately; scopes differ; no new-center coverage.", fontsize=9)
    fig.savefig(REPORTS / "uncertainty.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_results()
