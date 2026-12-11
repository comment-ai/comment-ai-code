"""Import collector JSONL files directly, or replay their original Kafka payloads.

Run from the repository root with a file or a directory of collector runs:

    python -m ingest.app.jsonl replay data/
    python -m ingest.app.jsonl import data/run_20261211_120000

Replay requires confluent-kafka. Direct import requires the ETL from #32, its
database credentials, and PSEUDONYMIZE_SALT or VK_PSEUDONYM_KEY. The ETL image
includes the dependencies. Mount the archive directory when running in Docker.
"""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


KINDS = ("groups", "posts", "comments")


@dataclass(frozen=True)
class ArchiveEvent:
    """Provide the event fields consumed by the shared ETL loader."""

    source: str
    line_number: int
    message_key: bytes
    payload: bytes

    def topic(self):
        return self.source

    def partition(self):
        return 0

    def offset(self):
        return self.line_number

    def key(self):
        return self.message_key

    def value(self):
        return self.payload


def archive_files(path):
    if path.is_file() and path.name in {f"{kind}.jsonl" for kind in KINDS}:
        return [path]
    if path.is_dir():
        files = [file for file in path.rglob("*.jsonl") if file.stem in KINDS]
        return sorted(files, key=lambda file: (file.parent, KINDS.index(file.stem)))
    return []


def event_key(kind, record):
    if kind == "groups":
        return str(record["id"]).encode()
    group_id = record.get("_group_id")
    if group_id is None:
        group_id = abs(int(record["owner_id"]))
    if kind == "posts":
        return f'{group_id}:{record["id"]}'.encode()
    return f'{group_id}:{record["post_id"]}:{record["id"]}'.encode()


def events(path, kind):
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            payload = line.strip()
            if payload:
                try:
                    record = json.loads(payload)
                    key = event_key(kind, record)
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{path}:{line_number}: invalid collector record") from error
                digest = sha256(payload).hexdigest()
                yield ArchiveEvent(f"jsonl:{kind}:{digest}", 0, key, payload)


def replay(files):
    from confluent_kafka import Producer

    producer = Producer({
        "bootstrap.servers": os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9094"),
        "enable.idempotence": True,
        "message.max.bytes": 5 * 1024 * 1024,
    })
    prefix = os.environ.get("KAFKA_TOPIC_PREFIX", "vk.raw.")
    failures = []

    def delivered(error, message):
        if error is not None and not failures:
            failures.append(error)

    for path in files:
        for event in events(path, path.stem):
            while not failures:
                try:
                    producer.produce(prefix + path.stem, event.value(), key=event.key(), on_delivery=delivered)
                    break
                except BufferError:
                    producer.poll(0.1)
            producer.poll(0)
            if failures:
                raise RuntimeError(f"Kafka delivery failed: {failures[0]}")
        if producer.flush(60):
            raise RuntimeError(f"Kafka delivery timed out for {path}")
        if failures:
            raise RuntimeError(f"Kafka delivery failed: {failures[0]}")


@contextmanager
def direct_loader():
    import clickhouse_connect
    from pymongo import MongoClient

    from ..etl import KeywordCategorizer, load, read_sources

    secret = os.environ.get("VK_PSEUDONYM_KEY") or os.environ.get("PSEUDONYMIZE_SALT")
    if not secret:
        raise ValueError("Set PSEUDONYMIZE_SALT or VK_PSEUDONYM_KEY")
    config = Path(os.environ.get("INGEST_CONFIG_DIR", "config"))
    sources = read_sources(config / "sources.csv")
    categorizer = KeywordCategorizer.from_file(config / "categories.json")
    key = secret.encode("utf-8")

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
        try:
            yield lambda event, kind: load(event, kind, mongo["vk"], analytics, sources, categorizer, key)
        finally:
            analytics.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("import", "replay"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    files = archive_files(args.path)
    if not files:
        parser.error("no groups.jsonl, posts.jsonl or comments.jsonl found")

    try:
        if args.mode == "replay":
            replay(files)
        else:
            with direct_loader() as load:
                for path in files:
                    for event in events(path, path.stem):
                        load(event, path.stem)
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"JSONL {args.mode} failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
