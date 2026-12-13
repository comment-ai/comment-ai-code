"""Потоковый режим: Kafka (vk.raw.*) → MongoDB + ClickHouse.

Гарантия «как минимум один раз»: смещения фиксируются только после успешной записи в обе базы.
Если запись упала, пачка обрабатывается повторно; дубли схлопываются по ключам (upsert в MongoDB,
ReplacingMergeTree в ClickHouse).

    python -m app.consumer
"""
from __future__ import annotations

import json
import logging
import signal
import time

from confluent_kafka import Consumer, KafkaError, KafkaException
from confluent_kafka.admin import AdminClient, NewTopic

from .config import Settings
from .pipeline import Batch, Pipeline
from .storage import ClickHouseWarehouse, MongoRawStore

log = logging.getLogger("ingest")


def ensure_topics(s: Settings, partitions: int = 3) -> None:
    admin = AdminClient({"bootstrap.servers": s.kafka_bootstrap})
    existing = set(admin.list_topics(timeout=15).topics)
    missing = [NewTopic(t, num_partitions=partitions, replication_factor=1) for t in s.topics.values() if t not in existing]
    if not missing:
        return
    for topic, fut in admin.create_topics(missing).items():
        try:
            fut.result()
            log.info("Создан топик %s", topic)
        except KafkaException as e:
            if e.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


def run() -> None:
    s = Settings()
    ensure_topics(s)
    pipeline = Pipeline(s, MongoRawStore(s), ClickHouseWarehouse(s))
    kind_by_topic = {topic: kind for kind, topic in s.topics.items()}

    consumer = Consumer({
        "bootstrap.servers": s.kafka_bootstrap,
        "group.id": s.consumer_group,
        "enable.auto.commit": False,
        "auto.offset.reset": "earliest",
        "max.poll.interval.ms": 600_000,
    })
    consumer.subscribe(list(s.topics.values()))
    log.info("Слушаем %s на %s", list(s.topics.values()), s.kafka_bootstrap)

    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    batch, started = Batch(), time.monotonic()
    try:
        while not stopping:
            for msg in consumer.consume(num_messages=s.batch_size, timeout=1.0):
                if msg.error():
                    if msg.error().code() != KafkaError._PARTITION_EOF:
                        log.warning("Kafka: %s", msg.error())
                    continue
                try:
                    batch.add(kind_by_topic[msg.topic()], json.loads(msg.value()))
                except (json.JSONDecodeError, UnicodeDecodeError, KeyError) as e:
                    # «Ядовитое» сообщение не должно блокировать поток — пропускаем и логируем
                    log.error("Пропущено битое сообщение %s[%s]@%s: %s", msg.topic(), msg.partition(), msg.offset(), e)

            full = len(batch) >= s.batch_size
            due = len(batch) > 0 and time.monotonic() - started >= s.batch_seconds
            if full or due or (stopping and len(batch)):
                _process_with_retry(pipeline, batch)
                consumer.commit(asynchronous=False)
                batch, started = Batch(), time.monotonic()
            elif not len(batch):
                started = time.monotonic()
    finally:
        consumer.close()
        log.info("Остановлено")


def _process_with_retry(pipeline: Pipeline, batch: Batch, attempts: int = 10) -> None:
    for attempt in range(1, attempts + 1):
        try:
            pipeline.process(batch)
            return
        except Exception:  # базы временно недоступны — ждём и повторяем, смещения не фиксируем
            delay = min(60, 2 ** attempt)
            log.exception("Ошибка записи пачки (попытка %d/%d), повтор через %d с", attempt, attempts, delay)
            time.sleep(delay)
    raise RuntimeError("Не удалось записать пачку — останавливаемся, чтобы не потерять данные")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run()
