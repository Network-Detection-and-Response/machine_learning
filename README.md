
# NDR ML Detector

ML-сервис для `Network-Detection-and-Response/backend`: Random Forest, четыре класса (`Normal`, `PortScan`, `DDoS`, `BruteForce`), FastAPI и воспроизводимое обучение. Версия v2 исключает портовые признаки и разделяет обучение, калибровку и тест по уникальным входам модели.

**Граница готовности:** код ML, тесты и исследовательская модель готовы к передаче. Переносимость на живой C# sensor пока не подтверждена: направление потоков, байты и окна агрегации отличаются от CICIDS2017. HTTP-совместимость не доказывает качество обнаружения. Подробности: [аудит интеграции](docs/integration_audit.md), [результаты модели](reports/model_card.md).

## Запуск в Windows / PyCharm

Нужен Python 3.12. Сохранённая модель проверена с точными версиями из `requirements.lock`; они включают зависимости тестов. Обычный `pip install .` оставлен для разработки, но для поставляемого артефакта используйте lock-файл.

```powershell
cd D:\NetworkDetection
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn ndr_ml.api:app --host 127.0.0.1 --port 8000
```

Модель по умолчанию: `models/ndr_classifier_v2.joblib`. В PyCharm рабочая директория должна быть корнем проекта. Для другого пути задайте `$env:MODEL_PATH = 'полный путь к модели'`. Файл `.env.example` служит примером; автоматически `.env` не читается.

Проверка: `GET /health` — процесс; `GET /ready` — загруженная модель и метаданные; `/docs` — Swagger. Без исправной модели readiness и предсказания отвечают 503, liveness остаётся доступной.

## Обучение и честная оценка

Поместите исходные CSV CICIDS2017 в `data/raw`, затем:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_cicids2017.py --out data/processed/ndr_flows_v2.csv
.\.venv\Scripts\python.exe -m ndr_ml.train --csv data/processed/ndr_flows_v2.csv --n-jobs 2
```

Конвертер сохраняет `capture_id` (имя исходного файла относительно data/raw). Порты не используются моделью. Из 14 входных признаков Pipeline выбирает 12. Одинаковые входы, включая различающиеся только портами или теряющие различие при float32-преобразовании Random Forest, всегда попадают в одну часть. Разбиение примерно 60/20/20 **по группам**, поэтому доли строк могут отличаться. Все четыре класса обязательны в каждой части. Seed подбирается только по наличию классов, не по метрикам.

Random Forest обучается на train, фиксируется через `FrozenEstimator`, после чего sigmoid-калибровка обучается только на calibration. Test используется только для отчёта. `models/metrics_v2.json` содержит F1, confusion matrix, log loss, Brier (сумма по классам, диапазон 0..2), ECE, количества строк/классов, пересечения, версии библиотек и SHA-256 данных/модели. Старая v1 и baseline не перезаписываются.

Для независимых захватов:

```powershell
.\.venv\Scripts\python.exe -m ndr_ml.train --csv data/sensor_labelled.csv --split capture --out models/sensor_candidate.joblib --metrics reports/sensor_training.json
```

Формат CSV: `label,dst_port,duration_ms,total_packets,total_bytes,syn,ack,rst,capture_id`. Это реальные измерения сенсора с независимой разметкой. Значения — неотрицательные целые, flags не превышают packets. Захваты с одинаковыми входами объединяются в группы. Если независимых групп недостаточно для четырёх классов в трёх частях, команда завершится ошибкой; скрытого перехода к случайным строкам нет. CICIDS2017 с его расписанием атак не гарантирует такую возможность.

Отдельная проверка уже обученной модели на новых данных **без переобучения**:

```powershell
.\.venv\Scripts\python.exe -m ndr_ml.evaluate --model models/ndr_classifier_v2.joblib --csv data/new_labelled.csv --reference-csv data/processed/ndr_flows_v2.csv --out reports/external_evaluation.json
```

Артефакт и reference CSV должны быть из доверенного источника. Новые метрики нельзя называть независимыми, если проверка выявляет общие входные векторы/захваты либо происхождение данных не подтверждено. Даже нулевое пересечение не подтверждает совпадение семантики измерений.

## HTTP-контракт

`POST /predict` и `/predict_batch` принимают одинаковый формат; максимум 500 потоков с уникальными UUID:

```json
{"flows":[{"flow_id":"00000000-0000-0000-0000-000000000001","src_ip":"192.0.2.10","dst_ip":"198.51.100.5","src_port":54321,"dst_port":443,"protocol":"TCP","duration_ms":1500,"total_packets":45,"total_bytes":35000,"tcp_flags":{"syn":1,"ack":40,"rst":0}}]}
```

Ответ: `{"predictions":[...]}` — ровно один результат на входной UUID, в том же порядке; каждый содержит `flow_id`, `probabilities` для четырёх классов, `predicted_class`, `ml_confidence`, `anomaly_indicators`. Вероятности конечные, в [0,1], сумма 1. ML-поле `ml_confidence = 1 - P(Normal)` — суммарный score атак; backend игнорирует его и сам вычисляет score сильнейшего класса атаки. Индикаторы — эвристики, не атрибуция решения модели. Неверный запрос даёт 422; неработающая модель — 503.

## Поставка модели

Обученная v2 включена в репозиторий по пути [`models/ndr_classifier_v2.joblib`](models/ndr_classifier_v2.joblib), вместе с [`метриками`](models/metrics_v2.json) и SHA-256. После клонирования она доступна без повторного обучения. Исходные данные, предыдущие модели и новые экспериментальные артефакты остаются исключены из Git.

При необходимости подготовьте отдельный архив для передачи:

```powershell
.\.venv\Scripts\python.exe scripts/package_model.py --out dist/ndr-model-v2.zip
# На машине получателя: SHA-256 берётся из доверенного файла отправителя.
.\.venv\Scripts\python.exe scripts/install_model.py dist/ndr-model-v2.zip --sha256 <SHA256> --destination models
```

Joblib может выполнять код при загрузке: используйте только доверенный артефакт. SHA-256 проверяет целостность, а не доверие к автору. Скрипт создаёт локальный архив; загрузка в GitHub Release не выполняется автоматически. В текущей поставке v2 хранится непосредственно в Git.

## Docker и backend

```powershell
docker compose up --build -d
docker compose logs -f ml-service
```

Образ собирается без модели: `./models` монтируется только для чтения. Сервис работает непривилегированным пользователем, healthcheck использует `/ready`, порт опубликован на localhost. Отсутствующая модель не заменяется фиктивными предсказаниями.

В backend явно включите `ML_ENABLED=true`. Если backend и ML в общей Docker-сети, задайте `ML_SERVICE_URL=http://ml-service:8000` и подключите сервис к этой сети. Для backend в Docker Desktop и ML на Windows-хосте используется `http://host.docker.internal:8000`; сетевую доступность надо проверять отдельно. Текущий backend по умолчанию отключает ML. Не увеличивайте размер batch выше 500 без разбиения запросов.

## Проверки

```powershell
.\.venv\Scripts\python.exe -m pytest -q
# Пока сервер запущен; это синтетическая HTTP-нагрузка, не оценка распознавания.
.\.venv\Scripts\python.exe scripts/benchmark_api.py --base-url http://127.0.0.1:8000 --iterations 10 --concurrency 2
```

Результаты: `reports/http_benchmark.json`. Для живой приёмки нужны независимые размеченные данные sensor и работающий backend. Выявленные upstream-проблемы с нулевыми портами и flood summaries перечислены в аудите; изменения Python не устраняют их.
