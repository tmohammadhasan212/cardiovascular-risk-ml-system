"""Training-only monotone probability recalibration and research threshold choice."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import balanced_accuracy_score, log_loss


class MonotoneSigmoid:
    """Positive-slope logistic recalibration of clipped probability logits."""

    def fit(self, probability, y):
        p, y = np.asarray(probability, dtype=float), np.asarray(y, dtype=float)
        if set(np.unique(y)) != {0, 1} or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError("Recalibration requires finite probabilities and both binary classes")
        x = logit(np.clip(p, 1e-6, 1 - 1e-6))

        def objective(parameters):
            slope, intercept = parameters
            z = slope * x + intercept
            residual = expit(z) - y
            loss = np.mean(np.logaddexp(0, z) - y * z) + 1e-6 * ((slope - 1) ** 2 + intercept ** 2)
            gradient = np.array([np.mean(residual * x) + 2e-6 * (slope - 1),
                                 np.mean(residual) + 2e-6 * intercept])
            return loss, gradient

        result = minimize(objective, [1., 0.], jac=True, method="L-BFGS-B",
                          bounds=[(.001, 20.), (-20., 20.)])
        if not result.success:
            raise ValueError(f"Probability recalibration failed: {result.message}")
        self.slope_, self.intercept_ = map(float, result.x)
        return self

    def predict(self, probability):
        x = logit(np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6))
        return expit(self.slope_ * x + self.intercept_)


def mean_site_log_loss(y, probability, groups):
    y, probability, groups = np.asarray(y), np.asarray(probability), np.asarray(groups)
    return float(np.mean([log_loss(y[groups == group], probability[groups == group], labels=[0, 1])
                          for group in sorted(set(groups))]))


def choose_threshold(y, probability, groups):
    """Equal-site, equal-class criterion; does not encode a clinical error cost."""
    y, probability, groups = np.asarray(y), np.asarray(probability), np.asarray(groups)
    scan = []
    for threshold in np.linspace(.1, .9, 81):
        threshold = round(float(threshold), 2)
        score = np.mean([balanced_accuracy_score(y[groups == site],
                                                probability[groups == site] >= threshold)
                         for site in sorted(set(groups))])
        scan.append({"threshold": threshold, "mean_site_balanced_accuracy": float(score)})
    best_score = max(row["mean_site_balanced_accuracy"] for row in scan)
    tied = [row for row in scan if abs(row["mean_site_balanced_accuracy"] - best_score) <= 1e-12]
    selected = min(tied, key=lambda row: (round(abs(row["threshold"] - .5), 10), row["threshold"]))
    return selected["threshold"], scan
