"""Load VK Kafka events into MongoDB and ClickHouse."""

import csv
from datetime import datetime
import json
import logging
import os
from pathlib import Path

import clickhouse_connect
from confluent_kafka import Consumer, KafkaError, KafkaException
from pymongo import MongoClient

from .app.categorize import MODEL_NAME, KeywordCategorizer
from .app.normalize import normalize_comments, normalize_post

LOG = logging.getLogger(__name__)
KINDS = ("groups", "posts", "comments")


def read_sources(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(line for line in source if line.strip() and not line.lstrip().startswith("#"))
        return {row["screen_name"].lower(): row for row in rows}


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def analytics_row(record, collected_at):
    # ClickHouse stores author pseudonyms in an Int64 column. Zero denotes an absent ID.
    author = record["author_id"]
    return {
        **record,
        "author_id": int.from_bytes(bytes.fromhex(author[:16]), "big", signed=True) if author else 0,
        "created_at": timestamp(record["created_at"]),
        "collected_at": timestamp(record["collected_at"]) if record["collected_at"] else collected_at,
    }


def insert(client, table, rows):
    columns = list(rows[0])
    client.insert(table, [[row[column] for column in columns] for row in rows], column_names=columns)


def load(event, kind, raw_db, analytics, sources, categorizer, key):
    raw = json.loads(event.value())
    event_id = f"{event.topic()}:{event.partition()}:{event.offset()}"
    raw_db[kind].update_one(
        {"_id": event_id},
        {"$setOnInsert": {"key": event.key().decode() if event.key() else None, "payload": raw}},
        upsert=True,
    )

    collected_at = timestamp(raw["_collected_at"])
    if kind == "groups":
        screen_name = raw.get("screen_name") or raw.get("_screen_name") or ""
        source = sources.get(screen_name.lower(), {})
        insert(analytics, "groups", [{
            "group_id": int(raw["id"]),
            "screen_name": screen_name,
            "name": raw.get("name") or "",
            "district": source.get("district") or "",
            "kind": source.get("kind") or "",
            "members_count": raw.get("members_count") or 0,
            "collected_at": collected_at,
        }])
    elif kind == "posts":
        post = analytics_row(normalize_post(raw, key), collected_at)
        label = categorizer.label(post["text"])
        insert(analytics, "posts", [post])
        insert(analytics, "post_labels", [{
            "group_id": post["group_id"],
            "post_id": post["post_id"],
            "model": MODEL_NAME,
            "categories": label.categories,
            "is_complaint": label.is_complaint,
            "score": label.score,
            "labeled_at": collected_at,
        }])
    else:
        comments = [analytics_row(comment, collected_at) for comment in normalize_comments(raw, key)]
        insert(analytics, "comments", comments)


def main():
    logging.basicConfig(level=logging.INFO)
    secret = os.environ.get("VK_PSEUDONYM_KEY") or os.environ.get("PSEUDONYMIZE_SALT")
    if not secret:
        raise SystemExit("Set PSEUDONYMIZE_SALT (or VK_PSEUDONYM_KEY) before starting ingest")
    key = secret.encode("utf-8")
    config = Path(os.environ.get("INGEST_CONFIG_DIR", "config"))
    sources = read_sources(config / "sources.csv")
    categorizer = KeywordCategorizer.from_file(config / "categories.json")
    topics = {os.environ.get("KAFKA_TOPIC_PREFIX", "vk.raw.") + kind: kind for kind in KINDS}

    with MongoClient(
        host=os.environ.get("MONGO_HOST", "localhost"),
        username=os.environ["MONGO_USER"],
        password=os.environ["MONGO_PASSWORD"],
        authSource="admin",
    ) as mongo:
        analytics = clickhouse_connect.get_client(
            host=os.environ.get("CLICKHOUSE_HOST", "localhost"),
            port=int(os.environ.get("CLICKHOUSE_HTTP_PORT", "8123")),
            username=os.environ["CLICKHOUSE_USER"],
            password=os.environ["CLICKHOUSE_PASSWORD"],
            database="vk",
        )
        consumer = Consumer({
            "bootstrap.servers": os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9094"),
            "group.id": os.environ.get("INGEST_KAFKA_GROUP", "vk-ingest"),
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
            "max.partition.fetch.bytes": 6 * 1024 * 1024,
        })
        try:
            consumer.subscribe(list(topics))
            while True:
                event = consumer.poll(1)
                if event is None:
                    continue
                if event.error():
                    if event.error().code() in (KafkaError.UNKNOWN_TOPIC_OR_PART, KafkaError._UNKNOWN_TOPIC):
                        continue
                    raise KafkaException(event.error())
                try:
                    load(event, topics[event.topic()], mongo["vk"], analytics, sources, categorizer, key)
                    consumer.commit(message=event, asynchronous=False)
                except Exception:
                    LOG.error("Ingest failed at %s[%d] offset %d", event.topic(), event.partition(), event.offset())
                    raise
        except KeyboardInterrupt:
            pass
        finally:
            consumer.close()
            analytics.close()


if __name__ == "__main__":
    main()
