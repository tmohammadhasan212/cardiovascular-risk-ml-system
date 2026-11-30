"""Exploratory deterministic feature representations, with explicit missingness.

Names are retained for compatibility. These are mathematical candidates, not
validated clinical indexes, calibrated probabilities or treatment thresholds.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED_FEATURES = (
    'hr_max_ratio', 'bp_chol_product', 'exang_oldpeak_interaction', 'age_risk_flag',
)


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add selected legacy candidates before fold-fitted imputation.

    hr_max_ratio uses the approximate 220-age denominator with the inherited
    [40,220] numerical clip. Product/interaction and age>=60 are exploratory
    representations, without established clinical-index or guideline status.
    Unknown parents produce unknown derived values, including the age flag.
    """

    def __init__(self, include_engineered=True, engineered_features=None):
        self.include_engineered = include_engineered
        self.engineered_features = engineered_features
        self.engineered_feature_names = list(ENGINEERED_FEATURES)

    def _selected(self):
        selected = list(ENGINEERED_FEATURES if self.engineered_features is None else self.engineered_features)
        if len(set(selected)) != len(selected) or not set(selected) <= set(ENGINEERED_FEATURES):
            raise ValueError('Unknown or duplicate engineered-feature name')
        return selected if self.include_engineered else []

    @staticmethod
    def _frame(X):
        from src.config import settings
        if isinstance(X, pd.DataFrame):
            if not X.columns.is_unique or not set(settings.ALL_FEATURE_COLUMNS) <= set(X.columns):
                raise ValueError('Unique columns with all 13 measured features required')
            return X.copy()
        array = np.asarray(X)
        if array.ndim != 2 or array.shape[1] != len(settings.ALL_FEATURE_COLUMNS):
            raise ValueError('Array input requires exactly 13 ordered measured columns')
        return pd.DataFrame(array, columns=settings.ALL_FEATURE_COLUMNS)

    def fit(self, X, y=None):
        frame = self._frame(X)
        self._selected()
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = len(frame.columns)
        return self

    def transform(self, X):
        selected = self._selected()
        if not self.include_engineered:
            return X.copy()
        frame = self._frame(X)
        if set(selected) & set(frame.columns):
            raise ValueError('Derived columns must not already exist in the measured input')
        for name in selected:
            parents = {'hr_max_ratio': ['age', 'thalach'],
                       'bp_chol_product': ['trestbps', 'chol'],
                       'exang_oldpeak_interaction': ['exang', 'oldpeak'],
                       'age_risk_flag': ['age']}[name]
            inputs = frame[parents].astype(float)
            if np.isinf(inputs.to_numpy()).any():
                raise ValueError('Infinite parent measurements are not supported')
            if name == 'hr_max_ratio':
                derived = inputs.thalach / np.clip(220. - inputs.age, 40., 220.)
            elif name == 'bp_chol_product':
                derived = inputs.trestbps * inputs.chol / 1000.
            elif name == 'exang_oldpeak_interaction':
                derived = inputs.exang * inputs.oldpeak
            else:
                derived = (inputs.age >= 60).astype(float)
            frame[name] = derived.where(inputs.notna().all(axis=1), np.nan)
        return frame

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            from src.config import settings
            input_features = getattr(self, 'feature_names_in_', settings.ALL_FEATURE_COLUMNS)
        return np.asarray(list(input_features) + self._selected(), dtype=object)
