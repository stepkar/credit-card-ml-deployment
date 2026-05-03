import pytest

from app.api import app, handler


def make_payload():
    return {
        'LIMIT_BAL': 50000,
        'SEX': 2,
        'EDUCATION': 2,
        'MARRIAGE': 1,
        'AGE': 35,
        'PAY_0': 0, 'PAY_2': 0, 'PAY_3': 0, 'PAY_4': 0, 'PAY_5': 0, 'PAY_6': 0,
        'BILL_AMT1': 1000, 'BILL_AMT2': 1500, 'BILL_AMT3': 2000,
        'BILL_AMT4': 1200, 'BILL_AMT5': 800, 'BILL_AMT6': 500,
        'PAY_AMT1': 200, 'PAY_AMT2': 200, 'PAY_AMT3': 200,
        'PAY_AMT4': 200, 'PAY_AMT5': 200, 'PAY_AMT6': 200,
    }


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as c:
        yield c


def test_health(client):
    response = client.get('/healthz')
    assert response.status_code == 200
    body = response.get_json()
    assert body['status'] == 'healthy'
    assert 'available_models' in body
    assert 'expected_features' in body


@pytest.mark.skipif(not handler.models, reason='модели не обучены')
def test_predict_default(client):
    response = client.post('/predict', json=make_payload())
    assert response.status_code == 200
    body = response.get_json()
    assert body['prediction'] in (0, 1)
    assert 0.0 <= body['probability'] <= 1.0
    assert body['model_version'] in handler.models


@pytest.mark.skipif('v1' not in handler.models, reason='v1 не обучена')
def test_predict_v1(client):
    response = client.post('/predict?model_version=v1', json=make_payload())
    assert response.status_code == 200
    assert response.get_json()['model_version'] == 'v1'


@pytest.mark.skipif('v2' not in handler.models, reason='v2 не обучена')
def test_predict_v2(client):
    response = client.post('/predict?model_version=v2', json=make_payload())
    assert response.status_code == 200
    assert response.get_json()['model_version'] == 'v2'


def test_predict_missing_features(client):
    if not handler.models:
        pytest.skip('модели не обучены')
    response = client.post('/predict', json={'LIMIT_BAL': 50000})
    assert response.status_code == 400
    assert 'error' in response.get_json()


def test_predict_unknown_version(client):
    if not handler.models:
        pytest.skip('модели не обучены')
    response = client.post('/predict?model_version=v999', json=make_payload())
    assert response.status_code == 404


def test_predict_empty_body(client):
    if not handler.models:
        pytest.skip('модели не обучены')
    response = client.post('/predict', data='not json', content_type='text/plain')
    assert response.status_code == 400


def test_predict_wrong_types(client):
    if not handler.models:
        pytest.skip('модели не обучены')
    bad = make_payload()
    bad['LIMIT_BAL'] = 'много'
    response = client.post('/predict', json=bad)
    assert response.status_code == 400
