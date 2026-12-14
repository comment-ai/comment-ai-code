"""REST API над витриной ClickHouse — для React-дашборда и внешних клиентов.

Документация: http://localhost:8000/docs
"""
from __future__ import annotations

import os
from datetime import date
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from pydantic import Field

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


GroupId = Annotated[int, Field(ge=1, le=2**64 - 1)]


def filters(
    date_from: date | None = None,
    date_to: date | None = None,
    group_id: list[GroupId] | None = Query(None, description="id пабликов"),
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


# Deduplicate collected snapshots and select one label per post for the requested model.
POSTS_CTE = """
WITH filtered_posts AS (
    SELECT * FROM (
        SELECT p.group_id AS group_id, p.post_id AS post_id,
               toTimeZone(p.created_at, 'Europe/Moscow') AS created_at,
               g.screen_name AS screen_name, p.text AS text,
               if(empty(g.district), '(общегородские)', g.district) AS district,
               p.comments AS comment_count, p.likes AS like_count,
               p.reposts AS repost_count, p.views AS view_count,
               l.categories AS categories, l.is_complaint AS is_complaint
        FROM (SELECT * FROM posts FINAL) AS p
        LEFT JOIN (SELECT * FROM groups FINAL) AS g ON p.group_id = g.group_id
        LEFT JOIN (
            SELECT * FROM post_labels FINAL WHERE model = {model:String}
        ) AS l ON p.group_id = l.group_id AND p.post_id = l.post_id
    ) AS post_data
    WHERE {where}
)
"""
PERIODS = {
    "day": "toDate(created_at)",
    "week": "toMonday(created_at)",
    "month": "toStartOfMonth(created_at)",
}


def post_query(request: Request, selection: Filters, sql: str, **extra_params: Any):
    if selection.date_from and selection.date_to and selection.date_from > selection.date_to:
        raise HTTPException(422, "date_from должна быть не позже date_to")
    where, params = selection.where(with_labels=False)
    params["model"] = selection.model
    if selection.categories:
        where += " AND hasAny(categories, {categories:Array(String)})"
        params["categories"] = selection.categories
    if selection.only_complaints:
        where += " AND is_complaint = 1"
    return query(request, POSTS_CTE.replace("{where}", where) + sql, {**params, **extra_params})


@app.get("/groups", summary="Список сообществ")
def groups(
    request: Request,
    group_id: list[GroupId] | None = Query(None, description="id пабликов"),
    district: list[str] | None = Query(None, description="районы из config/sources.csv"),
):
    where, params = Filters(group_ids=group_id, districts=district).where(with_labels=False)
    return query(request, f"""
        SELECT group_id, screen_name, name, district, kind, members_count, collected_at
        FROM (
            SELECT group_id, screen_name, name, kind, members_count, collected_at,
                   if(empty(g.district), '(общегородские)', g.district) AS district
            FROM (SELECT * FROM groups FINAL) AS g
        )
        WHERE {where}
        ORDER BY name, group_id
    """, params)


@app.get("/stats", summary="Общая статистика")
def stats(request: Request, selection: Filters = Depends(filters)):
    return post_query(request, selection, """
        SELECT uniqExact(group_id) AS groups, count() AS posts,
               countIf(is_complaint) AS complaints, sum(comment_count) AS comments,
               sum(like_count) AS likes, sum(repost_count) AS reposts, sum(view_count) AS views
        FROM filtered_posts
    """)[0]


@app.get("/dynamics", summary="Динамика жалоб")
def dynamics(
    request: Request,
    selection: Filters = Depends(filters),
    period: Literal["day", "week", "month"] = "day",
):
    return post_query(request, selection, f"""
        SELECT {PERIODS[period]} AS period_start, count() AS posts,
               countIf(is_complaint) AS complaints
        FROM filtered_posts
        GROUP BY period_start
        ORDER BY period_start
    """)


@app.get("/districts", summary="Показатели по районам")
def districts(request: Request, selection: Filters = Depends(filters)):
    return post_query(request, selection, """
        SELECT district, uniqExact(group_id) AS groups, count() AS posts,
               countIf(is_complaint) AS complaints, sum(comment_count) AS comments
        FROM filtered_posts
        GROUP BY district
        ORDER BY complaints DESC, district
    """)


@app.get("/top-posts", summary="Наиболее обсуждаемые публикации")
def top_posts(
    request: Request,
    selection: Filters = Depends(filters),
    limit: int = Query(20, ge=1, le=100),
):
    return post_query(request, selection, """
        SELECT group_id, post_id, created_at, screen_name, district, text,
               categories, is_complaint, comment_count AS comments
        FROM filtered_posts
        ORDER BY comments DESC, created_at DESC, group_id, post_id
        LIMIT {limit:UInt32}
    """, limit=limit)
