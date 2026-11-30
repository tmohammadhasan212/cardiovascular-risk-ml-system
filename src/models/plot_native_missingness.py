"""Plot saved source-only learning curves and outer-site error tradeoffs."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.native_missingness import REPORTS


def plot_results():
    result = json.loads((REPORTS / "results.json").read_text())
    curve = pd.read_csv(REPORTS / "learning_curve_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for model, label, color in [("fixed_incumbent", "Incumbent", "#475569"), ("fixed_native_hgb", "Fixed native HGB", "#b45309")]:
        rows = curve[curve.model == model]
        for column, style, suffix in [("train_balanced_accuracy", "--", "training"), ("validation_balanced_accuracy", "-", "excluded center")]:
            axes[0].plot(rows.fraction * 100, rows[column], style, marker="o", color=color, label=f"{label}: {suffix}")
    axes[0].set(xlabel="Fraction of available outer-training data (%)", ylabel="Equal-center balanced accuracy",
                xticks=[35, 65, 100], ylim=(.6, .9), title="Fixed-model learning curves (source only)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=.2)
    x = np.arange(2)
    for offset, key, label, color in [(-.18, "fp", "False positives", "#0284c7"), (.18, "fn", "False negatives", "#b45309")]:
        values = [result["nested_summary"][stage][key] for stage in ["reference", "candidate"]]
        bars = axes[1].bar(x + offset, values, width=.34, color=color, label=label)
        axes[1].bar_label(bars, padding=3)
    axes[1].set(xticks=x, xticklabels=["Refitted reference", "Selected procedure"], ylabel="Errors across 734 outer-validation rows",
                title="Nested source-center errors", ylim=(0, 145))
    axes[1].legend(frameon=False, fontsize=8)
    fig.supxlabel("Exploratory historical data; failed gate; reused holdout not scored; no accuracy ceiling proven.", fontsize=9)
    fig.savefig(REPORTS / "comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_results()
