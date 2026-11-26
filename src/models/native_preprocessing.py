"""Portable training-only handling of entirely unobserved feature columns."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class EmptyTrainingColumnGuard(TransformerMixin, BaseEstimator):
    """Use a constant for all-empty training columns; retain partial native NaN.

    sklearn 1.9.1 binning fails on all-NaN columns. Held-out values must never
    determine a replacement. Kept in an importable module for CLI serialization.
    """

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        if values.ndim != 2:
            raise ValueError("Expected a feature matrix")
        self.n_features_in_ = values.shape[1]
        self.empty_ = np.isnan(values).all(axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self, "empty_")
        values = np.array(X, dtype=float, copy=True)
        if values.ndim != 2 or values.shape[1] != self.n_features_in_:
            raise ValueError("Feature width changed")
        values[:, self.empty_] = 0.
        return values
