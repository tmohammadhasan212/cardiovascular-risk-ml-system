"""Render frozen shared-feature assessment outputs without refitting models."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.models.external_validation import REPORT_DIR


def plot_results(reports=REPORT_DIR):
    result = json.loads((reports / "results.json").read_text())
    name = result["selected_model"]
    external = result["evaluations"]["external"][name]
    internal = result["evaluations"]["source_holdout"][name]
    bounds = external["confidence_intervals_95"]["roc_auc"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for evaluation, label, color in [(internal, "Source holdout (n=184)", "#64748b"),
                                      (external, "External (n=303)", "#0369a1")]:
        curve = evaluation["roc_curve"]
        axes[0].plot(curve["fpr"], curve["tpr"], color=color, linewidth=2,
                     label=f"{label}: AUC {evaluation['metrics']['roc_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="#888888", linewidth=1, label="Prior baseline: AUC 0.500")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02),
                title=f"Reduced {name}: age, sex, fbs")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    axes[0].grid(alpha=.15)
    cm = external["metrics"]["confusion_matrix"]
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    axes[1].imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
    for (i, j), value in np.ndenumerate(matrix):
        axes[1].text(j, i, str(value), ha="center", va="center", fontsize=18,
                     color="white" if value > matrix.max() / 2 else "black")
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Absent", "Present"], yticklabels=["Absent", "Present"],
                xlabel="Predicted disease", ylabel="Source diagnosis", title="External confusion counts (n=303)")
    fig.supxlabel(f"External AUC 95% stratified-bootstrap interval: {bounds['lower']:.3f}–{bounds['upper']:.3f}. Target-boundary mismatch remains unresolved.", fontsize=9)
    fig.savefig(reports / "external_assessment.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_results()
