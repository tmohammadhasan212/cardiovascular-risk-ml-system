"""Render saved evaluation evidence and its population-role registry; no fitting."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.evaluation_review import REPORTS, load_protocol
from src.models.missingness_study import digest


def write_population_registry():
    protocol = load_protocol()
    registry = {"review_id": protocol["experiment_id"], "populations_are_not_additive": True,
                "patient_identity_available": False,
                "roles": [
                    {"population": "eligible historical multicenter source", "records": 918, "raw_records": 920,
                     "role": "source population after fixed exclusions", "fresh_independent_validation": False},
                    {"population": "frozen source-training partition", "records": protocol["training_records"],
                     "role": "only rows used for current nested fitting, tuning and scoring", "fresh_independent_validation": False},
                    {"population": "frozen combined holdout", "records": protocol["reused_source_holdout_records"],
                     "role": "previously exposed; excluded from current fits and scores", "fresh_independent_validation": False},
                    {"population": "original Cleveland cohort", "records": 303,
                     "role": "historical overlapping subset of source, original 242/61 benchmark", "fresh_independent_validation": False},
                    {"population": "four historical full-cohort held-out-site experiments", "records": 918,
                     "role": "overlapping source research histories; distinct training sizes from current source-only site review",
                     "fresh_independent_validation": False},
                    {"population": "source-distinct 303-record external research cohort", "records": 303,
                     "role": "three-compatible-feature exploratory assessment only; files/performance not read by current workflow",
                     "validates_active_13_feature_model": False, "fresh_independent_validation_for_active_contract": False},
                ], "pending": "Fresh representative cohort with compatible 13-input/target definitions",
                "source_cohort_sha256": protocol["source_cohort_sha256"], "registry_source_sha256": digest(__file__)}
    (REPORTS / "population_registry.json").write_text(json.dumps(registry, indent=2) + "\n")


def plot_results():
    result = json.loads((REPORTS / "results.json").read_text())
    table = pd.read_csv(REPORTS / "repeat_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for scheme, label, color in [("stratified_split", "Source mixture: split seeds", "#475569"),
                                 ("held_out_site", "Excluded center: estimator seeds", "#b45309")]:
        data = table[(table.scheme == scheme) & (table.stage == "selected")].sort_values("repeat_seed")
        axes[0].plot(data.repeat_seed.astype(str), data.mean_outer_roc_auc, marker="o", color=color, label=label)
    axes[0].axhline(.5, color="#94a3b8", linestyle="--", label="Dummy: per-fold AUC=0.50")
    axes[0].set(xlabel="Predeclared seed", ylabel="Mean outer-fold ROC-AUC", ylim=(.45, .95), title="Separate sensitivity experiments")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    axes[0].grid(axis="y", alpha=.2)
    frequency = pd.DataFrame(result["selection_frequency"])
    families = sorted(frequency.family.unique())
    labels = {"Logistic Regression": "Logistic", "Random Forest": "Random forest", "Support Vector Machine": "SVM"}
    x = np.arange(len(families))
    for offset, scheme, label, color in [(-.18, "stratified_split", "Stratified: 15 outer folds", "#475569"),
                                        (.18, "held_out_site", "Held-out center: 12 outer folds", "#b45309")]:
        values = [int(frequency.loc[(frequency.scheme == scheme) & (frequency.family == family), "selected_folds"].sum()) for family in families]
        bars = axes[1].bar(x + offset, values, width=.34, color=color, label=label)
        axes[1].bar_label(bars, padding=3)
    axes[1].set(xticks=x, xticklabels=[labels.get(f, f) for f in families], ylabel="Outer-fold selections",
                title="Selected families vary with evaluation design", ylim=(0, 12))
    axes[1].legend(frameon=False, fontsize=8)
    fig.supxlabel("Historical source data; dependent repeats; ranges are not confidence intervals; no best-seed deployment.", fontsize=9)
    fig.savefig(REPORTS / "stability.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    write_population_registry()
    plot_results()
