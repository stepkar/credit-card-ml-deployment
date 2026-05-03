import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_ROOT / 'app'
for p in (str(PROJECT_ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import settings
from app.model_registry import ModelRegistry


FEATURE_NAMES = [
    'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
    'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
    'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
    'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6',
]
TARGET = 'default.payment.next.month'


def clean_categories(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['EDUCATION'] = df['EDUCATION'].replace({0: 4, 5: 4, 6: 4})
    df['MARRIAGE'] = df['MARRIAGE'].replace({0: 3})
    return df


def load_data(path: Path):
    df = pd.read_csv(path)
    df = clean_categories(df)
    X = df[FEATURE_NAMES].copy()
    y = df[TARGET].astype(int)
    return X, y


@ModelRegistry.register('v1')
def build_pipeline_v1():
    return Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight='balanced',
        )),
    ])


@ModelRegistry.register('v2')
def build_pipeline_v2():
    return Pipeline([
        ('clf', GradientBoostingClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
        )),
    ])


def train_and_save(version: str, data_path: Path) -> Path:
    if version not in ModelRegistry.available():
        raise ValueError(f"неизвестная версия модели: {version!r}")

    X, y = load_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    pipeline = ModelRegistry.get(version)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        'version': version,
        'f1': round(f1_score(y_test, y_pred), 4),
        'precision': round(precision_score(y_test, y_pred), 4),
        'recall': round(recall_score(y_test, y_pred), 4),
        'roc_auc': round(roc_auc_score(y_test, y_proba), 4),
        'train_size': len(X_train),
        'test_size': len(X_test),
    }

    print(f'=== model {version} ===')
    for k, v in metrics.items():
        print(f'{k}: {v}')
    print(classification_report(y_test, y_pred, digits=4))

    settings.models_dir.mkdir(parents=True, exist_ok=True)

    out_path = settings.models_dir / f'model_{version}.pkl'
    joblib.dump(pipeline, out_path)
    print(f"сохранено в {out_path}")

    metrics_path = settings.models_dir / f'metrics_{version}.json'
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"метрики в {metrics_path}")

    return out_path


def main():
    all_versions = ModelRegistry.available()

    parser = argparse.ArgumentParser(description='обучение моделей для сервиса прогнозирования дефолта')
    parser.add_argument(
        '--version',
        choices=all_versions + ['all'],
        default='all',
        help='какую модель обучить',
    )
    parser.add_argument(
        '--data',
        default=str(settings.data_path),
        help='путь к csv-файлу с датасетом',
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Опять не положил датасет, что ж ты будешь делать! Посмотри:{data_path}")

    versions = all_versions if args.version == 'all' else [args.version]
    for v in versions:
        train_and_save(v, data_path)


if __name__ == '__main__':
    main()
