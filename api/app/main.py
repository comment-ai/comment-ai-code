"""REST API над витриной ClickHouse — для React-дашборда и внешних клиентов.

Документация: http://localhost:8000/docs
"""
from __future__ import annotations

import os
from datetime import date
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware

from .cache import cached
from .db import client, rows
from .filters import Filters

app = FastAPI(title="VK City Complaints API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o],
    allow_methods=["GET"],
    allow_headers=["*"],
)


def filters(
    date_from: date | None = None,
    date_to: date | None = None,
    group_id: list[int] | None = Query(None, description="id пабликов"),
    district: list[str] | None = Query(None, description="районы из config/sources.csv"),
    category: list[str] | None = Query(None, description="категории (ЖКХ, дороги, …)"),
    only_complaints: bool = False,
    model: str = Query("keywords", description="модель разметки из vk.post_labels"),
) -> Filters:
    return Filters(date_from, date_to, group_id, district, category, only_complaints, model)


def query(request: Request, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    key = f"api:{request.url.path}?{request.url.query}"
    return cached(key, lambda: jsonable_encoder(rows(sql, params)))


@app.get("/health")
def health():
    try:
        client().command("SELECT 1")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"ClickHouse недоступен: {e}") from e
    return {"status": "ok"}
