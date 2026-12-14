"""Загрузка данных из витрины ClickHouse в pandas.

Подключение берётся из переменных окружения (те же, что в .env): CLICKHOUSE_HOST, CLICKHOUSE_HTTP_PORT,
CLICKHOUSE_USER, CLICKHOUSE_PASSWORD. С хоста при запущенном docker compose — localhost:8123.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def _client():
    import clickhouse_connect

    return clickhouse_connect.get_client(
        host=os.getenv("CLICKHOUSE_HOST", "localhost"),
        port=int(os.getenv("CLICKHOUSE_HTTP_PORT", "8123")),
        username=os.getenv("CLICKHOUSE_USER", "default"),
        password=os.getenv("CLICKHOUSE_PASSWORD", ""),
        database=os.getenv("CLICKHOUSE_DB", "vk"),
    )


def query_df(sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
    return _client().query_df(sql, parameters=params or {})


def posts(model: str = "keywords") -> pd.DataFrame:
    """Один пост — одна строка; categories — список категорий по выбранной модели разметки."""
    return query_df(
        """
        SELECT p.*, l.categories AS categories, l.is_complaint AS is_complaint, l.sentiment AS sentiment
        FROM vk.v_posts AS p
        LEFT JOIN (SELECT * FROM vk.post_labels FINAL WHERE model = {model:String}) AS l
               ON l.group_id = p.group_id AND l.post_id = p.post_id
        """,
        {"model": model},
    )


def comments() -> pd.DataFrame:
    return query_df("SELECT * FROM vk.comments FINAL")


def write_labels(df: pd.DataFrame, model: str) -> None:
    """Записать разметку ML-модели в vk.post_labels. Ожидаются колонки group_id, post_id, categories,
    и по желанию is_complaint, sentiment, score."""
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    rows = [
        [int(r.group_id), int(r.post_id), model, list(r.categories), int(getattr(r, "is_complaint", 0) or 0),
         str(getattr(r, "sentiment", "") or ""), float(getattr(r, "score", 0.0) or 0.0), now]
        for r in df.itertuples()
    ]
    _client().insert(
        "post_labels", rows,
        column_names=["group_id", "post_id", "model", "categories", "is_complaint", "sentiment", "score", "labeled_at"],
    )


def report_path(name: str) -> Path:
    REPORTS.mkdir(exist_ok=True)
    return REPORTS / name


def explode_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Пост с несколькими категориями → несколько строк; без категорий → «другое»."""
    out = df.copy()
    out["category"] = out["categories"].apply(lambda c: list(c) if c is not None and len(c) else ["другое"])
    return out.explode("category")
