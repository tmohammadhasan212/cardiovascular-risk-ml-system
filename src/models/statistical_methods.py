"""Explicit paired resampling and assumption-dependent comparison primitives."""

from itertools import product

import numpy as np
from scipy.stats import t as student_t

METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "brier_score", "log_loss"]


def case_weights(sites, target, resamples, seed):
    """One multinomial count per record, shared by all repeated model predictions."""
    sites, target = np.asarray(sites), np.asarray(target)
    if sites.shape != target.shape or not len(target) or set(target) != {0, 1} or resamples < 1:
        raise ValueError("Valid aligned sites, binary target and positive resamples required")
    rng = np.random.default_rng(seed)
    counts = np.zeros((resamples, len(target)), dtype=np.int16)
    for site in sorted(set(sites)):
        for label in [0, 1]:
            indices = np.flatnonzero((sites == site) & (target == label))
            if len(indices):
                draws = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), size=resamples)
                if draws.max() > np.iinfo(counts.dtype).max:
                    raise ValueError("Bootstrap count exceeds storage range")
                counts[:, indices] = draws
    return counts


def weighted_metrics(y, predicted, probability, weights):
    """Vectorized fixed-prediction metrics; weighted AUC gives half credit to ties."""
    y, predicted, p = np.asarray(y), np.asarray(predicted), np.asarray(probability, dtype=float)
    w = np.asarray(weights, dtype=float)
    if (y.ndim != 1 or predicted.shape != y.shape or p.shape != y.shape or w.ndim != 2 or w.shape[1] != len(y)
            or set(y) != {0, 1} or not set(predicted) <= {0, 1} or not np.isfinite(w).all()
            or (w < 0).any() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any()):
        raise ValueError("Invalid fixed-prediction weighted inputs")
    positive, negative = w @ (y == 1), w @ (y == 0)
    if (positive <= 0).any() or (negative <= 0).any():
        raise ValueError("Resample loses an outer-fold class; no draws silently dropped")
    tp, tn = w @ ((y == 1) & (predicted == 1)), w @ ((y == 0) & (predicted == 0))
    fp, fn, total = negative - tn, positive - tp, positive + negative
    recall, specificity = tp / positive, tn / negative
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    f1 = 2 * tp / (2 * tp + fp + fn)
    order = np.argsort(p, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(p[order]) != 0) + 1]
    sorted_weights = w[:, order]
    pos_by_score = np.add.reduceat(sorted_weights * (y[order] == 1), starts, axis=1)
    neg_by_score = np.add.reduceat(sorted_weights * (y[order] == 0), starts, axis=1)
    auc = (pos_by_score * (np.cumsum(neg_by_score, axis=1) - .5 * neg_by_score)).sum(axis=1) / (positive * negative)
    clipped = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
    loss = -(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))
    return np.column_stack([(tp + tn) / total, (recall + specificity) / 2, precision, recall, specificity,
                            f1, auc, w @ ((y - p) ** 2) / total, w @ loss / total])


def sign_flip(differences):
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or not 1 <= len(values) <= 20 or not np.isfinite(values).all():
        raise ValueError("Finite center-level differences required; at most20 centers")
    signs = np.array(list(product([-1., 1.], repeat=len(values))))
    null = np.mean(signs * values, axis=1)
    effect = float(values.mean())
    p = float(np.mean(np.abs(null) >= abs(effect) - 1e-14))
    return {"effect": effect, "raw_p": p, "units": len(values), "sign_patterns": len(null),
            "unit_differences": values.tolist(), "null_statistics": null.tolist()}


def corrected_t(differences, test_train_ratios, alpha=.05):
    values, ratios = np.asarray(differences, dtype=float), np.asarray(test_train_ratios, dtype=float)
    if (values.ndim != 1 or len(values) < 2 or ratios.shape != values.shape or not np.isfinite(values).all()
            or not np.isfinite(ratios).all() or (ratios <= 0).any() or not 0 < alpha < 1):
        raise ValueError("Aligned finite fold differences and positive test/train ratios required")
    n, effect = len(values), float(values.mean())
    variance, ratio = float(np.var(values, ddof=1)), float(ratios.mean())
    correction = 1 / n + ratio
    base = {"effect": effect, "units": n, "degrees_of_freedom": n - 1, "mean_test_train_ratio": ratio,
            "sample_variance": variance, "correction_factor": correction, "naive_se": float(np.sqrt(variance / n))}
    if variance <= 1e-30:
        return {**base, "status": "degenerate_variance", "corrected_se": None, "t_statistic": None,
                "raw_p": 1., "ci_low": None, "ci_high": None}
    se = float(np.sqrt(correction * variance))
    statistic = effect / se
    width = float(student_t.ppf(1 - alpha / 2, n - 1)) * se
    return {**base, "status": "approximate_overlap_corrected", "corrected_se": se, "t_statistic": statistic,
            "raw_p": float(2 * student_t.sf(abs(statistic), n - 1)), "ci_low": effect - width, "ci_high": effect + width}


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Finite p-values in [0,1] required")
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1., np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result
