# Аудит интеграции ML, backend и sensor

Дата: 26 ноября 2026. Это статическая сверка исходников и JSON-контракта, а не подтверждение запуска sensor → backend → PostgreSQL → ML.

## Проверенные версии

- Backend `main`: [`5de45e0bbf40c9d1d42ef5a05c3cc41b1a465996`](https://github.com/Network-Detection-and-Response/backend/commit/5de45e0bbf40c9d1d42ef5a05c3cc41b1a465996), commit от 25 ноября 2026.
- Sensor `main`: [`3f376f59e88e05f3e3c2f71fbba9ff352f59ded5`](https://github.com/Network-Detection-and-Response/sensor/commit/3f376f59e88e05f3e3c2f71fbba9ff352f59ded5), commit от 20 ноября 2026.
- Локальный ML: `D:\NetworkDetection`, базовый HEAD `a2ae5a7df8dd6de36ee2565e3dfb024bd8df240d`; изменения текущей доработки ещё не имеют нового commit SHA.

Ссылки закреплены за проверенными commit SHA. Более поздний upstream требует повторной сверки.

## Контракт backend → ML

Go отправляет `POST ${ML_SERVICE_URL}/predict`, `Content-Type: application/json`, тело `{"flows":[...]}`. Каждая запись содержит UUID `flow_id`, IP-адреса, nullable MAC-адреса, порты, protocol, `duration_ms`, `total_packets`, `total_bytes`, `tcp_flags` со счётчиками `syn`, `ack`, `rst`.

Go читает ответ `{"predictions":[{"flow_id":"UUID","probabilities":{"Normal":0.1,"PortScan":0.7,"DDoS":0.1,"BruteForce":0.1}}]}`. Требуется ровно один ответ на UUID: посторонние и повторные UUID запрещены. Значения всех четырёх классов конечные, в [0,1], сумма отличается от 1 максимум на 0.02. Порядок результатов не обязан совпадать с запросом. Читаемый ответ ограничен 1 MiB; стандартный timeout — 5 секунд.

Источники: [types.go](https://github.com/Network-Detection-and-Response/backend/blob/5de45e0bbf40c9d1d42ef5a05c3cc41b1a465996/internal/integrations/ml/types.go#L15), [client.go](https://github.com/Network-Detection-and-Response/backend/blob/5de45e0bbf40c9d1d42ef5a05c3cc41b1a465996/internal/integrations/ml/client.go#L42).

Дополнительные ML-поля `predicted_class`, `ml_confidence`, `anomaly_indicators` не входят в Go `PredictResponse` и не используются backend. Score ML `1 - P(Normal)` нельзя отождествлять с `ml_confidence` сохранённого инцидента: Go выбирает сильнейший класс атаки, сравнивает его вероятность с порогом 0.60 и сохраняет именно её. При `Normal` как максимальном классе инцидент не создаётся. Источник: [agent.go](https://github.com/Network-Detection-and-Response/backend/blob/5de45e0bbf40c9d1d42ef5a05c3cc41b1a465996/internal/agent/agent.go#L73).

## Семантика признаков sensor

| Поле | C# sensor | Отличие от CICIDS-подготовки |
| --- | --- | --- |
| Направление | Направленный 5-tuple; обратные пакеты образуют другую запись | CIC-конвертер складывает forward и backward |
| `total_packets` | Пакеты направленного flow, дошедшие до агрегатора | Сумма двух направлений в CIC |
| `total_bytes` | Сумма `capture.Data.Length`, включая захваченный Ethernet-заголовок; не гарантированная wire length при усечении | Равенство с `Total Length of Fwd/Bwd Packets` не установлено |
| `duration_ms` | `max(0, LastSeenMs - FirstSeenMs)`; один пакет даёт 0 мс | CIC-конвертер отбрасывает исходную длительность ≤0 и округляет микросекунды вверх до минимум 1 мс |
| TCP flags | Число пакетов с установленным битом; SYN+ACK увеличивает оба счётчика | Совпадение названий CIC-колонок не доказывает одинаковую семантику |
| Завершение | Idle 30 с, hard 5 мин или RST; экспорт каждые 3 с по конфигу | Окна генерации CIC-записей с ними не сверены |

Источники: [FlowKey.cs](https://github.com/Network-Detection-and-Response/sensor/blob/3f376f59e88e05f3e3c2f71fbba9ff352f59ded5/CyberSensor/Models/FlowKey.cs), [FlowMetrics.cs](https://github.com/Network-Detection-and-Response/sensor/blob/3f376f59e88e05f3e3c2f71fbba9ff352f59ded5/CyberSensor/Models/FlowMetrics.cs), [FlowTable.cs](https://github.com/Network-Detection-and-Response/sensor/blob/3f376f59e88e05f3e3c2f71fbba9ff352f59ded5/CyberSensor/Aggregation/FlowTable.cs), [PacketParser.cs](https://github.com/Network-Detection-and-Response/sensor/blob/3f376f59e88e05f3e3c2f71fbba9ff352f59ded5/CyberSensor/Capture/PacketParser.cs#L63), [appsettings.json](https://github.com/Network-Detection-and-Response/sensor/blob/3f376f59e88e05f3e3c2f71fbba9ff352f59ded5/CyberSensor/appsettings.json).

Следствие: совпадение JSON не подтверждает переносимость модели на живой sensor. Нужен одинаковый PCAP, обработанный обеими реализациями, либо размеченные данные самого sensor. До такой проверки метрики CICIDS характеризуют исследовательский baseline.

## Несогласованности upstream

1. **Порты 0 отклоняются до ML.** ICMP имеет порты 0; сводки rate limiter имеют `src_port=0`. Backend принимает только 1..65535 и отклоняет весь batch при первой ошибке. Одна запись может заблокировать соседние корректные flows. Изменение Python API не исправляет этот upstream-отказ. Источники: [PacketParser.cs](https://github.com/Network-Detection-and-Response/sensor/blob/3f376f59e88e05f3e3c2f71fbba9ff352f59ded5/CyberSensor/Capture/PacketParser.cs#L42), [DroppedFloodAggregator.cs](https://github.com/Network-Detection-and-Response/sensor/blob/3f376f59e88e05f3e3c2f71fbba9ff352f59ded5/CyberSensor/Aggregation/DroppedFloodAggregator.cs#L77), [validate.go](https://github.com/Network-Detection-and-Response/backend/blob/5de45e0bbf40c9d1d42ef5a05c3cc41b1a465996/internal/service/ingestion/validate.go#L238).
2. **Сводки rate limiter не являются обычными flows.** Агрегация идёт по исходному IP, смешивая назначения/порты/протоколы и оставляя последнее назначение и протокол. При последнем UDP-пакете могут остаться TCP flags от более ранних пакетов. Нужен явный тип сводки и отдельная логика обработки. Источник: [DroppedFloodAggregator.cs](https://github.com/Network-Detection-and-Response/sensor/blob/3f376f59e88e05f3e3c2f71fbba9ff352f59ded5/CyberSensor/Aggregation/DroppedFloodAggregator.cs#L22).
3. **Валидация Go слабее ML.** Go допускает любой непустой protocol, не проверяет `flags <= total_packets`, bytes при нулевых packets и TCP flags у других протоколов. ML может вернуть 422 на уже принятые Go данные. Нормальные TCP/UDP-записи sensor соответствуют дополнительным ограничениям по конструкции, но совместимость всех JSON, принимаемых Go, не установлена. Источник: [validate.go](https://github.com/Network-Detection-and-Response/backend/blob/5de45e0bbf40c9d1d42ef5a05c3cc41b1a465996/internal/service/ingestion/validate.go#L120).
4. **Batch size:** backend и sensor используют 500 по умолчанию. Увеличение `MAX_FLOWS_PER_BATCH` или sensor `MaxBatchSize` выше лимита ML без разбиения запросов вызовет отказ.

## Подключение и границы проверки

Backend Compose не содержит ML-контейнер; по умолчанию `ML_ENABLED=false`, `ML_SERVICE_URL` пустой. Для ML на Windows-хосте: `ML_ENABLED=true`, `ML_SERVICE_URL=http://host.docker.internal:8000`. В общем Compose используйте DNS-имя ML-сервиса. Это инструкция конфигурации, а не свидетельство работающего соединения. Источник: [docker-compose.yml](https://github.com/Network-Detection-and-Response/backend/blob/5de45e0bbf40c9d1d42ef5a05c3cc41b1a465996/docker-compose.yml).

В этом аудите получены и сопоставлены исходники указанных SHA и локальные ML-файлы. Go backend, C# sensor, захват пакетов, PostgreSQL и полный сетевой маршрут не запускались. Mock/unit tests сами по себе не являются live-интеграцией.

Приёмка живой цепочки: включить ML, проверить `/ready`, отправить известный TCP batch через backend, дождаться persisted flow, проверить соответствующий запрос `/predict` и отсутствие `ml_predict_failed`; отдельно проверить ICMP/нулевые порты, flood summaries и недоступный ML. Качество распознавания проверять на независимых размеченных sensor-данных, а не по HTTP 200.
