"""Plot saved error-study evidence without fitting or changing decisions."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.error_audit import REPORTS


def plot_results(reports=REPORTS):
    result = json.loads((reports / "results.json").read_text())
    slices = pd.read_csv(reports / "source_audit_slices.csv")
    missing = slices[slices.dimension == "missing_count"].set_index("group").loc[["0", "1_to_3", "4_plus"]]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
    bars = axes[0].bar(np.arange(3), missing.false_negative_rate * 100, color="#64748b")
    axes[0].bar_label(bars, labels=[f"{r.fn}/{r.positives}" for _, r in missing.iterrows()], padding=3, fontsize=9)
    axes[0].set(xticks=np.arange(3), xticklabels=["0", "1-3", "4+"], xlabel="Missing predictors",
                ylabel="False negatives / positive cases (%)", title="Source diagnostic (734 OOF rows)", ylim=(0, 55))
    for ax, population, title in [(axes[1], result["nested_summary"], "Nested source validation (734)"),
                                   (axes[2], {k: v["metrics"]["confusion_matrix"] for k, v in result["reused_holdout"].items()}, "Reused source holdout (184)")]:
        x = np.arange(2)
        for offset, key, label, color in [(-.18, "fp", "False positives", "#0284c7"), (.18, "fn", "False negatives", "#b45309")]:
            values = [population[stage][key] for stage in ["reference", "candidate"]]
            bars = ax.bar(x + offset, values, width=.34, color=color, label=label)
            ax.bar_label(bars, padding=3, fontsize=9)
        maximum = max(population[stage][key] for stage in population for key in ["fp", "fn"])
        ax.set(xticks=x, xticklabels=["Reference", "Candidate"], ylabel="Error count", title=title, ylim=(0, maximum * 1.28))
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.supxlabel("Exploratory historical-source study; denominator labels are FN/positive cases; candidate not deployed.", fontsize=9)
    fig.savefig(reports / "comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_results()
