import json

import numpy as np
import pytest

from app.config import settings
from app.model_handler import FEATURE_NAMES, ModelHandler, preprocess_input

MODELS_DIR = settings.models_dir


@pytest.fixture(scope='module')
def loaded_handler():
    h = ModelHandler()
    h.load_all()
    return h


def make_features():
    return {name: 0.0 for name in FEATURE_NAMES}


def test_preprocess_correct():
    features = preprocess_input(make_features())
    assert features.shape == (1, len(FEATURE_NAMES))
    assert features.dtype == np.float64


def test_preprocess_missing_key():
    data = make_features()
    del data['AGE']
    with pytest.raises(ValueError):
        preprocess_input(data)


def test_preprocess_bad_type():
    data = make_features()
    data['LIMIT_BAL'] = 'abc'
    with pytest.raises(ValueError, match='не удалось привести признаки к числам'):
        preprocess_input(data)


def test_preprocess_preserves_order():
    data = {name: float(i) for i, name in enumerate(FEATURE_NAMES)}
    features = preprocess_input(data)
    expected = np.array([float(i) for i in range(len(FEATURE_NAMES))]).reshape(1, -1)
    np.testing.assert_array_equal(features, expected)


@pytest.mark.skipif(
    not all((MODELS_DIR / f'model_{v}.pkl').exists() for v in ('v1', 'v2')),
    reason='модели не обучены',
)
def test_model_output_shape(loaded_handler):
    features = preprocess_input(make_features())
    for version in loaded_handler.available():
        pred, proba = loaded_handler.predict(version, features)
        assert pred in (0, 1), f"prediction {pred} not binary"
        assert 0.0 <= proba <= 1.0, f"probability {proba} out of [0, 1]"


def test_metrics_file_exists(loaded_handler):
    if not loaded_handler.models:
        pytest.skip('модели не обучены')
    for version in loaded_handler.available():
        metrics_path = MODELS_DIR / f'metrics_{version}.json'
        assert metrics_path.exists(), f"metrics_{version}.json не найден"
        with open(metrics_path) as f:
            m = json.load(f)
        assert 'f1' in m
        assert 'recall' in m
        assert m['f1'] > 0
