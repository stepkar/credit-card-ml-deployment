import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
for path in (CURRENT_DIR, PROJECT_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from flask import Flask, jsonify, request

from config import settings
from model_handler import (
    FEATURE_NAMES,
    ModelHandler,
    ModelNotLoadedError,
    preprocess_input,
)


logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger('credit_api')

app = Flask(__name__)
app.json.ensure_ascii = False
handler = ModelHandler()
handler.load_all()


def log_event(payload):
    logger.info(json.dumps(payload, ensure_ascii=False, default=str))


def now_iso():
    return datetime.now(timezone.utc).isoformat()


@app.route('/healthz', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'available_models': handler.available(),
        'expected_features': FEATURE_NAMES,
    }), 200


@app.route('/predict', methods=['POST'])
def predict():
    received_at = now_iso()

    if not handler.models:
        log_event({'received_at': received_at, 'endpoint': '/predict',
                   'error': 'no models loaded', 'status': 503})
        return jsonify({'error': 'Нет загруженных моделек, обучите их через models/train_model.py. Подробнее в README.md'}), 503

    data = request.get_json(force=True, silent=True)
    if data is None or not isinstance(data, dict):
        return jsonify({'error': 'Ожидается json-объект. А это что?'}), 400

    requested = request.args.get('model_version') or data.get('model_version')

    try:
        version = str(requested) if requested is not None else handler.random_version()

        if not handler.has(version):
            return jsonify({
                'error': f"модель версии {version!r} недоступна",
                'available': handler.available(),
            }), 404

        payload = {k: v for k, v in data.items() if k != 'model_version'}
        features = preprocess_input(payload)
        prediction, probability = handler.predict(version, features)

        response = {'prediction': prediction, 'probability': probability, 'model_version': version}

        log_event({'received_at': received_at, 'endpoint': '/predict',
                   'model_version': version, 'prediction': prediction,
                   'probability': probability, 'status': 200})

        return jsonify(response), 200

    except ValueError as e:
        log_event({'received_at': received_at, 'endpoint': '/predict',
                   'error': str(e), 'status': 400})
        return jsonify({'error': str(e)}), 400

    except ModelNotLoadedError as e:
        return jsonify({'error': str(e)}), 503

    except Exception as e:
        log_event({'received_at': received_at, 'endpoint': '/predict',
                   'error': repr(e), 'status': 500})
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=settings.port)
    parser.add_argument('--host', default=settings.host)
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=False)
