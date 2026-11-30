"""Plot saved paired family metrics and ordered-grid coverage diagnostics."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.comparison_review import DUMMY, REPORTS


def plot_results():
    table = pd.read_csv(REPORTS / "family_summary.csv")
    audit = pd.read_csv(REPORTS / "search_audit.csv", keep_default_na=False)
    families = sorted(set(table.family) - {DUMMY})
    labels = {"AdaBoost": "AdaBoost", "Decision Tree": "Decision tree", "Gradient Boosting": "Gradient boost",
              "K-Nearest Neighbors": "KNN", "Logistic Regression": "Logistic", "Random Forest": "Random forest",
              "Support Vector Machine": "SVM", DUMMY: "Dummy prior"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    order = families + [DUMMY]
    y = np.arange(len(order))
    for offset, scheme, label, color in [(-.12, "stratified_split", "Stratified source mixture", "#475569"),
                                        (.12, "held_out_site", "Excluded source center", "#b45309")]:
        values = [float(table.loc[(table.scheme == scheme) & (table.family == family) & (table.metric == "roc_auc"), "mean"].iloc[0]) for family in order]
        axes[0].scatter(values, y + offset, color=color, s=45, label=label)
    axes[0].set(yticks=y, yticklabels=[labels[k] for k in order], xlim=(.45, .95),
                xlabel="Mean outer-fold ROC-AUC", title="Fixed-grid family comparison (alphabetical)")
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    counts = [int(audit.loc[audit.family == family, "endpoint_hit"].sum()) for family in families]
    bars = axes[1].barh(np.arange(len(families)), counts, color="#64748b")
    axes[1].bar_label(bars, labels=[f"{value}/27" for value in counts], padding=3, fontsize=9)
    axes[1].set(yticks=np.arange(len(families)), yticklabels=[labels[k] for k in families], xlim=(0, 31),
                xlabel="First/last listed grid value selected", title="Inner-grid endpoint diagnostics")
    axes[1].invert_yaxis()
    fig.supxlabel("Fixed budgets do not establish equal optimization; dependent historical folds; no new deployment winner.", fontsize=9)
    fig.savefig(REPORTS / "comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_results()
