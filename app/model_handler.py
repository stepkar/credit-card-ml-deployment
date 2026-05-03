import random

import joblib
import numpy as np

from config import settings


FEATURE_NAMES = [
    'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
    'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
    'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
    'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6',
]

MODELS_DIR = settings.models_dir


class ModelNotLoadedError(Exception):
    pass


class ModelHandler:
    def __init__(self):
        self.models = {}

    def load(self, version: str) -> None:
        path = settings.models_dir / f'model_{version}.pkl'
        self.models[version] = joblib.load(path)

    def load_all(self) -> None:
        for path in sorted(settings.models_dir.glob('model_*.pkl')):
            version = path.stem[len('model_'):]
            self.models[version] = joblib.load(path)

    def has(self, version: str) -> bool:
        return version in self.models

    def available(self) -> list[str]:
        return sorted(self.models.keys())

    def predict(self, version: str, features) -> tuple[int, float]:
        if version not in self.models:
            raise ModelNotLoadedError(f"модель {version!r} не загружена")
        model = self.models[version]
        prediction = int(model.predict(features)[0])
        probability = float(model.predict_proba(features)[0][1])
        return prediction, probability

    def random_version(self) -> str:
        if not self.models:
            raise ModelNotLoadedError("нет загруженных моделей")
        return random.choice(list(self.models.keys()))


def preprocess_input(data: dict) -> np.ndarray:
    if not isinstance(data, dict):
        raise ValueError("ожидался json-объект с признаками")
    missing = [name for name in FEATURE_NAMES if name not in data]
    if missing:
        raise ValueError(f"Нет признаков:{missing}")
    try:
        values = [float(data[name]) for name in FEATURE_NAMES]
    except (TypeError, ValueError) as e:
        raise ValueError(f"не удалось привести признаки к числам: {e}")
    return np.array(values, dtype=float).reshape(1, -1)
