# Итоговый проект по дисциплине «Внедрение моделей машинного обучения»
### сервис прогнозирования дефолта по кредитным картам. Flask, Docker, две версии модели с A/B-сплитом.

[ARCHITECTURE.md](ARCHITECTURE.md) | [ab_test_plan.md](ab_test_plan.md)

Docker repo: https://hub.docker.com/r/k0ba/credit-card-ml

## Цель
обернуть бинарную классификацию default.payment.next.month в REST-сервис, который умеет:
- отдавать /health для проверки живости
- принимать /predict с признаками клиента и возвращать прогноз и вероятность дефолта. и
- параллельно держать две версии модели (v1 - LogisticRegression, v2 - GradientBoosting) и переключать их через query-параметр или случайный сплит для A/B-теста

есть две модели: v1 (LogisticRegression) и v2 (GradientBoosting). можно выбрать конкретную или не указывать - тогда сервис сам выберет случайно(A/B-тест).

## структура
```
(.venv) stepankarsakov@Stepans-MacBook-Pro credit-card-ml-deployment % tree
.
├── ARCHITECTURE.md
├── README.md
├── ab_test_plan.md
├── app/          # конфиг+основной обработчик+реестр моделей при обучении+фласк 
│   ├── api.py             
│   ├── model_handler.py
│   ├── model_registry.py  
│   └── config.py          
├── models/ #модели + скрипт обучения
│   ├── train_model.py
│   ├── model_v1.pkl
│   ├── model_v2.pkl
│   ├── metrics_v1.json  
│   └── metrics_v2.json 
├── tests/
│   ├── conftest.py 
│   ├── test_api.py         
│   └── test_model.py       
├── data/
│   └── UCI_Credit_Card.csv
├── docker/
│   └── Dockerfile
├── docker-compose.yml
├── start.sh                #запуск одной кнопкой - обучение+сборка контейнеров+прогон тестов
└── requirements.txt

6 directories, 21 files
```

## Данные

UCI Credit Card Default Dataset, 30 000 клиентов, 23 признака. таргет - default.payment.next.month.

признаки: LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_0, PAY_2..PAY_6, BILL_AMT1..BILL_AMT6, PAY_AMT1..PAY_AMT6

(датасет необходимо положить в data/UCI_Credit_Card.csv)

## Быстрый старт
обучение, докер, пайтесты:
```bash
./start.sh
```
## Ручной запуск

### окружение

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### обучение моделей

```bash
python models/train_model.py --version all
```

читает data/UCI_Credit_Card.csv, сохраняет model_v1.pkl, model_v2.pkl и *.json в models/.

### запуск Flask
```bash
python app/api.py --port 5001 #(у меня 5000 занят)
```

### тесты
```bash
pytest tests/ -q
```

если модели не обучены - тесты на predict скипнутся, проверится только /healthz.

## API
### GET /healthz
```bash
curl -s http://localhost:5001/healthz
```

### Запрос в постмане:
![postman predict](docs/postman_predict.png)


```json
{
  "status": "healthy",
  "available_models": ["v1", "v2"],
  "expected_features": ["LIMIT_BAL", "SEX", "..."]
}
```

### POST /predict
```bash
curl -s -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 50000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
    "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 1000, "BILL_AMT2": 1500, "BILL_AMT3": 2000,
    "BILL_AMT4": 1200, "BILL_AMT5": 800,  "BILL_AMT6": 500,
    "PAY_AMT1": 200,  "PAY_AMT2": 200,  "PAY_AMT3": 200,
    "PAY_AMT4": 200,  "PAY_AMT5": 200,  "PAY_AMT6": 200
  }'
```

```json
{
  "prediction": 0,
  "probability": 0.1843,
  "model_version": "v2"
}
```

prediction: 0 - не дефолт, 1 - дефолт. probability - уверенность модели.

### выбор версии
три способа:

- не указывать ничего - сервер выберет случайно (50/50, A/B)
- query-параметр: POST /predict?model_version=v1
- поле в теле: {"model_version": "v2", "LIMIT_BAL": ...}

### коды ответов
  200 - OK  
  400 - кривой JSON или не хватает признаков (вернутся списком каких не хватает) 
  404  - запрошенная версия не загружена  
  503 - модели не обучены  
  500 - Аларм!!! Что-то явно не так)  

## Docker
### сборка и запуск
```bash
python models/train_model.py --version all
docker build -f docker/Dockerfile -t credit-card-ml:latest .
docker run --rm -p 5001:5001 --name credit-card-ml credit-card-ml:latest
```

### через docker-compose
```bash
docker compose up --build
```

docker-compose монтирует ./models в контейнер - можно обновить модели без пересборки образа.
### Docker Hub
```bash
docker tag credit-card-ml:latest <username>/credit-card-ml:latest
docker push <username>/credit-card-ml:latest
```

ссылка: https://hub.docker.com/r/<username>/credit-card-ml

## про production
### uWSGI + NGINX

из модуля 1: "для Flask используются веб-серверы Gunicorn, связка NGINX + uWSGI и ещё несколько"

встроенный Flask-сервер не подходит для прода - однопоточный и не решает проблему GIL. uWSGI запускает несколько воркеров, каждый из которых слушает входящие запросы и обрабатывает их параллельно. 

uWSGI - не самый оптимальный HTTP-роутер, он существует скорее для отладки. поэтому перед ним ставят NGINX. Из модуля: "NGINX - это веб-сервер, который оптимизирует нагрузку за счёт асинхронной архитектуры, управляемой событиями. совместная параллельная обработка позволяет не создавать новые потоки для каждого соединения. такая высокая производительность делает NGINX самым популярным веб-сервером в мире."

NGINX принимает входящие HTTP-запросы и передаёт их в uWSGI через сокет. сокет - это программный интерфейс для взаимодействия между двумя процессами, можно представить как специальный файл в памяти, в который один процесс пишет, а другой читает.

итоговая схема:

```
клиент -> NGINX (порт 80) -> сокет -> uWSGI (воркеры) -> Flask app
```

конфиг uWSGI (uwsgi.ini):

```bash
[uwsgi]
module = app.api:app
socket = /tmp/socket.sock
vacuum = true
processes = 4
master = true
```

конфиг NGINX (sites-available/server.conf):

```bash
server {
    listen 80;
    server_name localhost;
    location / {
        uwsgi_pass unix:/tmp/socket.sock;
        include uwsgi_params;
    }
}
```



### ONNX
- Из нашего первого модуля: Для конвертации различных фреймворков (не только DL) в формат ONNX и обратно существует ряд библиотек:
- ONNX-Tensorflow;
- Tensorflow-ONNX;
- Keras-ONNX;
- Sklearn-ONNX.

- пример::

```bash
from skl2onnx import to_onnx

onnx_model = to_onnx(pipeline, np.zeros((1, 23), dtype=np.float32))
with open('models/model_v1.onnx', 'wb') as f:
    f.write(onnx_model.SerializeToString())
```

### DVC и MLflow

DVC - как git, только для датасетов и pkl-файлов. можно воспроизвести точно то же обучение через dvc repro, тяжёлые файлы хранить в S3.

MLflow - трекинг экспериментов. каждый запуск train_model.py пишет параметры, метрики, артефакт. в реестре моделей есть стадии Staging/Production - удобно для CI/CD.

### логи

каждый /predict пишет одну json-строку в stdout: время, версия модели, предсказание, вероятность, статус. в production это подхватывает Filebeat и отправляет в ELK или Loki.

### RabbitMQ (концепт)

если нужен батч-скоринг или асинхронная обработка - выносим инференс за брокер сообщений. producer кладёт признаки в очередь, worker-контейнеры берут задачи и публикуют результаты. Чуть подробнее в [ARCHITECTURE.md](ARCHITECTURE.md)

### бизнес-метрики

помимо F1 и recall стоит смотреть на две вещи:

- ожидаемые потери: сумма вероятностей дефолта по одобренным заявкам, умноженная на суммы кредитов. если модель лучше - потери падают
- доля одобренных при том же допустимом уровне риска - если модель точнее, больше платёжеспособных клиентов получат кредит

## A/B-тест

подробный план в [ab_test_plan.md](ab_test_plan.md). коротко: v1 против v2, сплит 50/50 на стороне сервиса, основная метрика - F1, recall не должен падать.
