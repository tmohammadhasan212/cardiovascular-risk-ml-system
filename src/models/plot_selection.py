"""Render saved model-comparison ROC curves and confusion matrix without refitting."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.models.selection import REPORT_DIR


def plot_results(reports=REPORT_DIR):
    combined = json.loads((reports / "combined.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for model in combined["selection"]["ranking_by_training_cv"]:
        run = combined["models"][model]["test"]
        curve = run["roc_curve"]
        axes[0].plot(curve["fpr"], curve["tpr"], linewidth=1.6,
                     label=f"{model} ({run['metrics']['roc_auc']:.3f})")
    axes[0].set_title("Combined holdout: all tuned families (n=184)")
    for site in ["cleveland", "hungarian", "switzerland", "va"]:
        result = json.loads((reports / f"leave_out_{site}.json").read_text())
        model = result["selection"]["selected_model"]
        run = result["models"][model]["test"]
        curve = run["roc_curve"]
        axes[1].plot(curve["fpr"], curve["tpr"], linewidth=1.6,
                     label=f"{site}: {model} ({run['metrics']['roc_auc']:.3f})")
    axes[1].set_title("Held-out centers: training-selected models")
    for ax in axes:
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=.8)
        ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        ax.grid(alpha=.15)
    fig.savefig(reports / "roc_comparison.png", dpi=180)
    plt.close(fig)
    selected = combined["selection"]["selected_model"]
    counts = combined["models"][selected]["test"]["metrics"]["confusion_matrix"]
    matrix = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=18,
                color="white" if value > matrix.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Absent", "Present"],
           yticklabels=["Absent", "Present"], xlabel="Predicted disease", ylabel="Observed disease",
           title=f"Combined holdout: {selected} (n=184)")
    fig.savefig(reports / "confusion_matrix.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_results()
