# collector — сборщик данных из VK (Java 17)

Обходит стены пабликов через VK API (`groups.getById`, `wall.get`, `wall.getComments`) и отдаёт **сырые** ответы
в Kafka (`vk.raw.groups`, `vk.raw.posts`, `vk.raw.comments`) и/или в JSONL-файлы. Разбором и очисткой занимается `ingest`.

В каждый объект добавлены служебные поля: `_group_id`, `_screen_name`, `_collected_at`.
Ответы на комментарий лежат внутри него, в `thread.items` (ветки догружаются целиком).

## Запуск локально

```bash
mvn -q package
export VK_TOKEN=...        # сервисный ключ приложения VK
java -jar target/vk-collector.jar --groups-file ../config/sources.csv --since 2026-05-01 --sink file
```

## Запуск в Docker (из корня репозитория)

```bash
docker compose --profile collect run --rm collector \
  --groups-file /config/sources.csv --since 2026-05-01 --sink kafka
```

## Параметры

| Параметр | Описание |
|---|---|
| `--groups` / `--groups-file` | паблики через запятую или CSV (первая колонка — `screen_name`) |
| `--since`, `--until` | период публикации постов, `yyyy-MM-dd` |
| `--sink` | `kafka`, `file` или `both` (переменная `COLLECTOR_SINK`) |
| `--out-dir` | папка для JSONL при `file`/`both` |
| `--kafka-bootstrap`, `--topic-prefix` | адрес Kafka и префикс топиков (`KAFKA_BOOTSTRAP_SERVERS`, `KAFKA_TOPIC_PREFIX`) |
| `--every-minutes N` | режим наблюдения: повторять сбор каждые N минут |
| `--lookback-days N` | в режиме наблюдения пересобирать последние N дней (обновляются лайки/комментарии) |
| `--max-posts`, `--no-comments`, `--rps` | ограничения для пробных запусков |

Повторный сбор одного и того же периода безопасен: ключи сообщений одинаковые, в MongoDB и ClickHouse записи схлопываются.
