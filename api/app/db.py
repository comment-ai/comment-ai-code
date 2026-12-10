from __future__ import annotations

import os
import threading
from typing import Any

import clickhouse_connect

_local = threading.local()


def client():
    """Клиент clickhouse-connect не потокобезопасен — держим по одному на поток пула FastAPI."""
    c = getattr(_local, "client", None)
    if c is None:
        c = clickhouse_connect.get_client(
            host=os.getenv("CLICKHOUSE_HOST", "localhost"),
            port=int(os.getenv("CLICKHOUSE_HTTP_PORT", "8123")),
            username=os.getenv("CLICKHOUSE_USER", "default"),
            password=os.getenv("CLICKHOUSE_PASSWORD", ""),
            database=os.getenv("CLICKHOUSE_DB", "vk"),
        )
        _local.client = c
    return c


def rows(sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    result = client().query(sql, parameters=params or {})
    return [dict(zip(result.column_names, r)) for r in result.result_rows]
