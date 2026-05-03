#!/bin/bash
set -e

PORT=5001
DATA_PATH="data/UCI_Credit_Card.csv"
IMAGE_NAME="credit-card-ml:latest"
CONTAINER_NAME="credit-card-ml"
HASH_FILE="models/.train_hash"

compute_hash() {
    cat models/train_model.py app/model_handler.py app/model_registry.py 2>/dev/null | shasum | cut -d' ' -f1
}

echo "=== 1. обучение моделей ==="

MODELS_EXIST=true
for v in v1 v2; do
    [ -f "models/model_${v}.pkl" ] || MODELS_EXIST=false
done

CURRENT_HASH=$(compute_hash)
STORED_HASH=""
[ -f "$HASH_FILE" ] && STORED_HASH=$(cat "$HASH_FILE")

if $MODELS_EXIST && [ "$CURRENT_HASH" = "$STORED_HASH" ]; then
    echo "код не менялся и модели на месте — пропускаем обучение"
else
    python models/train_model.py --version all --data "$DATA_PATH"
    echo "$CURRENT_HASH" > "$HASH_FILE"

    echo ""
    echo "=== проверка моделей ==="
    for v in v1 v2; do
        if [ -f "models/model_${v}.pkl" ]; then
            echo "models/model_${v}.pkl — ok"
        else
            echo "models/model_${v}.pkl — НЕ НАЙДЕН, прерываем"
            exit 1
        fi
    done
fi

echo ""
echo "=== 2. docker ==="

if docker image inspect "$IMAGE_NAME" > /dev/null 2>&1; then
    echo "образ $IMAGE_NAME уже есть — пропускаем сборку"
else
    echo "собираем образ..."
    docker build -f docker/Dockerfile -t "$IMAGE_NAME" .
fi

if docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "контейнер $CONTAINER_NAME уже запущен — пропускаем запуск"
else
    echo "запускаем контейнер..."
    docker compose up -d
fi

echo ""
echo "=== ждём пока сервис поднимется (макс 40 сек) ==="
for i in $(seq 1 20); do
    if curl -sf "http://localhost:$PORT/healthz" > /dev/null 2>&1; then
        echo "сервис готов"
        break
    fi
    if [ "$i" -eq 20 ]; then
        echo "сервис не поднялся. логи контейнера:"
        docker logs "$CONTAINER_NAME" --tail 20
        exit 1
    fi
    echo "попытка $i/20..."
    sleep 2
done

echo ""
echo "=== 3. тест /health ==="
curl -s "http://localhost:$PORT/healthz" | python3 -m json.tool

echo ""
echo "=== тест /predict — норм клиент ==="
curl -s -X POST "http://localhost:$PORT/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 50000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
    "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 1000, "BILL_AMT2": 1500, "BILL_AMT3": 2000,
    "BILL_AMT4": 1200, "BILL_AMT5": 800,  "BILL_AMT6": 500,
    "PAY_AMT1": 200,  "PAY_AMT2": 200,  "PAY_AMT3": 200,
    "PAY_AMT4": 200,  "PAY_AMT5": 200,  "PAY_AMT6": 200
  }' | python3 -m json.tool

echo ""
echo "=== тест /predict — Этому не наливать! ==="
curl -s -X POST "http://localhost:$PORT/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 10000, "SEX": 1, "EDUCATION": 3, "MARRIAGE": 2, "AGE": 28,
    "PAY_0": 3, "PAY_2": 3, "PAY_3": 2, "PAY_4": 2, "PAY_5": 1, "PAY_6": 1,
    "BILL_AMT1": 9800, "BILL_AMT2": 9500, "BILL_AMT3": 9200,
    "BILL_AMT4": 8900, "BILL_AMT5": 8600, "BILL_AMT6": 8300,
    "PAY_AMT1": 0,    "PAY_AMT2": 0,    "PAY_AMT3": 100,
    "PAY_AMT4": 100,  "PAY_AMT5": 0,    "PAY_AMT6": 0
  }' | python3 -m json.tool

echo ""
echo "=== 4. pytest ==="
pytest tests/ -q
echo ""
echo "=== готово. сервис: http://localhost:$PORT ==="
echo "остановить: docker compose down"
