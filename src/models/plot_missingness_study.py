"""Plot saved source-only study results without refitting or loading external data."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.models.missingness_study import REPORTS, STAGES


def plot_results(reports=REPORTS):
    result = json.loads((reports / "results.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    sites = [fold["site"] for fold in result["nested_folds"]]
    for stage, label, color in [(STAGES[0], "Matched control", "#475569"),
                                 (STAGES[-1], "Complete candidate", "#b45309")]:
        values = [fold["evaluations"][stage]["metrics"]["balanced_accuracy"] for fold in result["nested_folds"]]
        axes[0].plot(sites, values, marker="o", color=color, linewidth=2,
                     label=f"{label} (macro {np.mean(values):.3f})")
    axes[0].set(ylabel="Balanced accuracy", ylim=(0, 1), title="Nested source-center validation")
    axes[0].tick_params(axis="x", labelsize=9)
    axes[0].grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    stages = [STAGES[0], STAGES[1], STAGES[2], STAGES[3], "deployed_reference"]
    threshold = result["final_decision"]["postprocessing"]["threshold"]
    labels = ["Control", "Candidate\nnative", "Chosen score\n>=0.50", f"Threshold\n{threshold:.2f}", "Active\nreference"]
    x = np.arange(len(stages))
    for offset, key, label, color in [(-.18, "fp", "False positive", "#0284c7"),
                                       (.18, "fn", "False negative", "#b45309")]:
        values = [result["source_holdout"][stage]["metrics"]["confusion_matrix"][key] for stage in stages]
        bars = axes[1].bar(x + offset, values, width=.34, color=color, label=label)
        axes[1].bar_label(bars, fontsize=9, padding=3)
    axes[1].set(xticks=x, xticklabels=labels, ylabel="Number of errors", title="Reused source holdout (n=184)", ylim=(0, 28))
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].legend(frameon=False, fontsize=8)
    fig.supxlabel("Research only: external cohort excluded; candidate not promoted; score bands are not clinical thresholds.", fontsize=9)
    fig.savefig(reports / "comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_results()
