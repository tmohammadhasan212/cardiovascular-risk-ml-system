"""Runtime explanation validity, deterministic RNG isolation and audit semantics."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ConstantInputWarning
from src.config import settings
from src.models.interpret import ModelExplainer
from src.models.predict import PredictionEngine
from src.models.explanation_review import audit_panel, pair_metrics


@pytest.fixture
def engine():
    return PredictionEngine()


@pytest.fixture
def patient():
    return dict(age=36, sex=0, cp=1, trestbps=115, chol=175, fbs=0, restecg=0,
                thalach=178, exang=0, oldpeak=0., slope=1, ca=0, thal=3)


def rng_equal(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


def test_seeded_explanations_repeat_exactly_without_changing_numpy_rng(engine, patient):
    explainer = engine.explainer
    frame = pd.DataFrame([patient])[settings.ALL_FEATURE_COLUMNS]
    state = np.random.get_state()
    first = explainer.explain_frame(frame)
    assert rng_equal(state, np.random.get_state())
    second = explainer.explain_frame(frame)
    assert rng_equal(state, np.random.get_state())
    np.testing.assert_array_equal(first['encoded_values'], second['encoded_values'])
    np.testing.assert_allclose(first['base_value'] + first['values'].sum(axis=1), first['scores'], atol=1e-6, rtol=0)
    assert first['values'].shape == (1, 13)
    for j, name in enumerate(settings.ALL_FEATURE_COLUMNS):
        indices = [i for i, base in enumerate(explainer.base_features) if base == name]
        assert indices
        assert first['values'][0, j] == pytest.approx(first['encoded_values'][0, indices].sum(), abs=1e-15)


@pytest.mark.parametrize('mode', ['nan', 'wrong_shape', 'wrong_sum', 'exception'])
def test_malformed_shap_is_unavailable_while_classifier_score_is_preserved(engine, patient, monkeypatch, mode):
    explainer = engine.explainer
    def invalid(transformed):
        if mode == 'exception':
            raise RuntimeError('Synthetic failure')
        if mode == 'wrong_shape':
            return np.zeros((1, 1))
        values = np.zeros((1, len(explainer.feature_names)))
        if mode == 'nan':
            values[0, 0] = np.nan
        return values
    monkeypatch.setattr(explainer, '_values', invalid)
    score = engine.pipeline.predict_proba(pd.DataFrame([patient])[settings.ALL_FEATURE_COLUMNS])[0, 1]
    result = engine.predict_patient(patient)
    assert result['model_score'] == round(float(score), 4)
    assert result['explanation_status'] == 'unavailable'
    assert result['feature_attributions'] == []
    assert result['explanation_base_value'] is None
    assert result['explanation_method'] is None and result['explanation_score_units'] is None
    assert explainer.last_error == 'calculation_or_validation_failed'


def test_rng_is_restored_even_if_kernel_shap_raises(engine, patient, monkeypatch):
    def fail(*args, **kwargs):
        np.random.random(10)
        raise RuntimeError('Synthetic SHAP failure')
    monkeypatch.setattr(engine.explainer.explainer, 'shap_values', fail)
    state = np.random.get_state()
    assert engine.explainer.explain_patient(patient) == []
    assert rng_equal(state, np.random.get_state())


def test_global_failure_never_substitutes_impurity_importance(engine, monkeypatch):
    assert hasattr(engine.pipeline.named_steps['classifier'], 'feature_importances_')
    # The old legacy branch used to silently return impurity importance here.
    engine.explainer.probability_space = False
    monkeypatch.setattr(engine.explainer, '_values', lambda *_: (_ for _ in ()).throw(ValueError('failure')))
    assert engine.explainer.get_global_importance() == []
    assert engine.explainer.last_error == 'calculation_or_validation_failed'


@pytest.mark.parametrize('representation', ['list', 'three_dimensions', 'single_output'])
def test_positive_class_shapes_are_selected_explicitly(engine, representation):
    p = len(engine.explainer.feature_names)
    negative, positive = np.ones((2, p)), np.full((2, p), 2.)
    raw = [negative, positive] if representation == 'list' else np.stack([negative, positive], axis=-1) if representation == 'three_dimensions' else positive
    np.testing.assert_array_equal(engine.explainer._positive_values(raw, 2), positive)


@pytest.mark.parametrize('kind', ['partial', 'unknown', 'corrupt_sum'])
def test_final_grouped_runtime_guard_rejects_bad_explanations(engine, patient, monkeypatch, kind):
    rows = engine.explainer.explain_patient(patient, top_n=100)
    if kind == 'partial':
        rows = [r for r in rows if r['base_feature'] != 'age']
    elif kind == 'unknown':
        rows[0]['base_feature'] = 'invented'
    else:
        rows[0]['attribution'] += .1
    monkeypatch.setattr(engine.explainer, 'explain_patient', lambda *a, **k: rows)
    result = engine.predict_patient(patient)
    assert result['explanation_status'] == 'unavailable' and result['feature_attributions'] == []
    assert result['explanation_base_value'] is None


def test_background_and_sampling_configuration_are_explicit(engine):
    explainer = ModelExplainer(engine.pipeline, engine.background_raw, probability_space=True,
                              background_size=12, background_seed=17, explanation_seed=73, nsamples=512)
    assert explainer.explainer.data.data.shape[0] == 12
    assert explainer.background_seed == 17 and explainer.explanation_seed == 73 and explainer.nsamples == 512
    with pytest.raises(ValueError):
        ModelExplainer(engine.pipeline, engine.background_raw, probability_space=True, background_size=0)


def test_audit_panel_is_balanced_and_fails_for_insufficient_cases():
    frame = pd.DataFrame({'target': [0]*6+[1]*7}, index=[f'case{i}' for i in range(13)])
    panel = audit_panel(frame)
    assert len(panel) == 8 and panel.target.value_counts().to_dict() == {0: 4, 1: 4}
    pd.testing.assert_frame_equal(panel, audit_panel(frame))
    with pytest.raises(ValueError):
        audit_panel(frame.iloc[3:])


def test_stability_metrics_report_denominators_and_do_not_equate_zero_with_agreement():
    a = np.array([.1, .05, -.03] + [0.]*10)
    b = np.array([-.1, .05, -.03] + [0.]*10)
    result = pair_metrics(a, b)
    assert result['top3_jaccard'] == 1 and result['absolute_rank_spearman'] == pytest.approx(1)
    assert result['signed_comparisons'] == 3 and result['signed_matches'] == 2
    with pytest.warns(ConstantInputWarning):
        zeros = pair_metrics(np.zeros(13), np.zeros(13))
    assert zeros['signed_comparisons'] == 0 and zeros['absolute_rank_spearman'] is None


def test_global_summary_evaluation_population_is_separate_from_reference(engine, monkeypatch):
    evaluation = engine.background_raw.sample(5, random_state=17)
    original = engine.explainer.explain_frame
    observed = []
    def tracked(frame):
        observed.extend(frame.index.tolist())
        return original(frame)
    monkeypatch.setattr(engine.explainer, 'explain_frame', tracked)
    result = engine.explainer.get_global_importance(top_n=13, evaluation_data=evaluation)
    assert observed == evaluation.index.tolist()
    assert len(result) == 13 and all(np.isfinite(r['importance']) for r in result)
    assert engine.explainer.explainer.data.data.shape[0] == 30
