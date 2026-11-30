"""Validated SHAP model associations; active explanations use model-output units."""

from threading import RLock
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.config import settings
from src.data.preprocessing import get_feature_names

# Kernel SHAP uses NumPy's process-global RNG. Serialize and restore its state.
_SHAP_RANDOM_LOCK = RLock()


class ModelExplainer:
    """Encoded-column SHAP, optionally grouped to original measured variables.

    The active probability_space=True path validates reconstruction of the
    positive-class output. Legacy native explainers retain model-specific units;
    those outputs must not be compared as probabilities across model families.
    """

    def __init__(self, pipeline: Pipeline, background_data: pd.DataFrame,
                 probability_space=False, *, background_size=30, background_seed=42,
                 explanation_seed=42, nsamples=256):
        if background_size < 1 or nsamples < 1 or len(background_data) < 1:
            raise ValueError('Nonempty background and positive sampling budgets required')
        self.pipeline = pipeline
        self.preprocessor = pipeline.named_steps['preprocessor']
        self.model = pipeline.named_steps['classifier']
        self.background_raw = background_data
        self.probability_space = probability_space
        self.background_size = background_size
        self.background_seed = background_seed
        self.explanation_seed = explanation_seed
        self.nsamples = nsamples
        self.last_error = None
        self.background_transformed = self.preprocessor.transform(background_data)
        self.feature_names = get_feature_names(self.preprocessor)
        self.base_features = [self._base_feature(name) for name in self.feature_names]
        classes = np.asarray(self.model.classes_)
        positive = np.flatnonzero(classes == 1)
        if len(positive) != 1:
            raise ValueError('Class 1 must be present exactly once')
        self.positive_index = int(positive[0])
        self._init_explainer()

    @staticmethod
    def _base_feature(name):
        matches = [c for c in settings.ALL_FEATURE_COLUMNS if name == c or name.startswith(c + '_')]
        if len(matches) != 1:
            raise ValueError(f'Unrecognized or ambiguous encoded feature: {name}')
        return matches[0]

    def _kernel(self):
        return shap.KernelExplainer(
            lambda x: self.model.predict_proba(x)[:, self.positive_index],
            shap.sample(self.background_transformed, self.background_size,
                        random_state=self.background_seed),
        )

    def _init_explainer(self):
        if self.probability_space:
            self.explainer = self._kernel()
            self.explainer_type = 'kernel_probability'
            return
        model_name = self.model.__class__.__name__
        try:
            if any(name in model_name for name in ('Forest', 'Boosting', 'Tree')):
                self.explainer = shap.TreeExplainer(self.model)
                self.explainer_type = 'tree'
            elif 'LogisticRegression' in model_name:
                self.explainer = shap.LinearExplainer(self.model, self.background_transformed)
                self.explainer_type = 'linear'
            else:
                self.explainer = self._kernel()
                self.explainer_type = 'kernel'
        except Exception:
            # An actual Kernel SHAP explanation is permitted; impurity importance
            # is never substituted for a failed SHAP calculation.
            self.explainer = self._kernel()
            self.explainer_type = 'kernel_fallback'

    def base_value(self):
        value = np.asarray(self.explainer.expected_value, dtype=float)
        if value.ndim == 0 or value.size == 1:
            base = float(value.reshape(-1)[0])
        elif value.ndim == 1 and value.size == len(self.model.classes_):
            base = float(value[self.positive_index])
        else:
            raise ValueError('Unexpected SHAP reference shape')
        if not np.isfinite(base):
            raise ValueError('Nonfinite SHAP reference')
        return base

    def _positive_values(self, raw, rows):
        if isinstance(raw, list):
            if len(raw) == len(self.model.classes_):
                raw = raw[self.positive_index]
            elif len(raw) == 1:
                raw = raw[0]
            else:
                raise ValueError('Unexpected SHAP class-list shape')
        values = np.asarray(raw, dtype=float)
        if values.ndim == 3 and values.shape[-1] == len(self.model.classes_):
            values = values[:, :, self.positive_index]
        if values.shape != (rows, len(self.feature_names)):
            raise ValueError('Unexpected SHAP feature/sample shape')
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite SHAP contributions')
        return values

    def _frame_values(self, frame):
        transformed = self.preprocessor.transform(frame)
        values = self._positive_values(self._values(transformed), len(frame))
        base = self.base_value()
        if self.probability_space:
            score = self.pipeline.predict_proba(frame)[:, self.positive_index]
            residual = base + values.sum(axis=1) - score
            if not np.isfinite(score).all() or np.max(np.abs(residual)) > 1e-6:
                raise ValueError('SHAP reconstruction failed')
        return values, base

    def explain_frame(self, frame):
        """Strict, complete audit output; raises rather than skipping failed cases."""
        if not self.probability_space:
            raise ValueError('Auditable frame output requires explicit model-output units')
        frame = frame[settings.ALL_FEATURE_COLUMNS]
        values, base = self._frame_values(frame)
        grouped = np.column_stack([
            values[:, [i for i, c in enumerate(self.base_features) if c == feature]].sum(axis=1)
            for feature in settings.ALL_FEATURE_COLUMNS
        ])
        if set(self.base_features) != set(settings.ALL_FEATURE_COLUMNS):
            raise ValueError('Incomplete original-feature coverage')
        scores = self.pipeline.predict_proba(frame)[:, self.positive_index]
        return {'values': grouped, 'encoded_values': values, 'base_value': base,
                'scores': scores, 'residuals': base + grouped.sum(axis=1) - scores}

    def get_global_importance(self, top_n: int = 10, *, evaluation_data=None) -> List[Dict[str, Any]]:
        """Descriptive importance over the provided background; no fake fallback."""
        self.last_error = None
        frame = self.background_raw if evaluation_data is None else evaluation_data
        try:
            if self.probability_space:
                values = self.explain_frame(frame)['values']
                names = settings.ALL_FEATURE_COLUMNS
            else:
                values, _ = self._frame_values(frame)
                names = self.feature_names
            ranking = [{'feature': name, 'importance': float(np.abs(values[:, i]).mean())}
                       for i, name in enumerate(names)]
            return sorted(ranking, key=lambda row: row['importance'], reverse=True)[:top_n]
        except Exception:
            self.last_error = 'calculation_or_validation_failed'
            return []

    def explain_patient(self, patient_dict: Dict[str, Any], top_n: int = 8) -> List[Dict[str, Any]]:
        """Validated encoded contributions; direction is a deprecated legacy name."""
        self.last_error = None
        try:
            frame = pd.DataFrame([patient_dict])[settings.ALL_FEATURE_COLUMNS]
            values, _ = self._frame_values(frame)
            contributions = []
            for name, base, value in zip(self.feature_names, self.base_features, values[0]):
                contribution = round(float(value), 8 if self.probability_space else 4)
                contributions.append({
                    'feature': name, 'base_feature': base, 'patient_value': patient_dict[base],
                    'attribution': contribution, 'abs_attribution': abs(contribution),
                    'direction': 'increases_risk' if contribution > 0 else 'decreases_risk' if contribution < 0 else 'neutral',
                })
            return sorted(contributions, key=lambda row: row['abs_attribution'], reverse=True)[:top_n]
        except Exception:
            self.last_error = 'calculation_or_validation_failed'
            return []

    def _values(self, transformed):
        if not self.explainer_type.startswith('kernel'):
            return self.explainer.shap_values(transformed)
        with _SHAP_RANDOM_LOCK:
            state = np.random.get_state()
            try:
                np.random.seed(self.explanation_seed)
                return self.explainer.shap_values(transformed, nsamples=self.nsamples,
                                                  l1_reg=0, silent=True)
            finally:
                np.random.set_state(state)
