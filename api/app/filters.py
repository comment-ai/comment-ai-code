"""Построение WHERE с параметрами на стороне сервера ClickHouse ({name:Type}).

Значения никогда не подставляются в текст запроса — только через параметры, поэтому SQL-инъекция невозможна
(в старом сервисе Analitic фильтры склеивались f-строками).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any


@dataclass
class Filters:
    date_from: date | None = None
    date_to: date | None = None
    group_ids: list[int] | None = None
    districts: list[str] | None = None
    categories: list[str] | None = None
    only_complaints: bool = False
    model: str = "keywords"

    def where(self, with_labels: bool = True) -> tuple[str, dict[str, Any]]:
        cond: list[str] = []
        params: dict[str, Any] = {}
        if self.date_from:
            cond.append("toDate(created_at) >= {date_from:Date}")
            params["date_from"] = self.date_from
        if self.date_to:
            cond.append("toDate(created_at) <= {date_to:Date}")
            params["date_to"] = self.date_to
        if self.group_ids:
            cond.append("has({group_ids:Array(UInt64)}, group_id)")
            params["group_ids"] = self.group_ids
        if self.districts:
            cond.append("has({districts:Array(String)}, district)")
            params["districts"] = self.districts
        if with_labels:
            cond.append("model = {model:String}")
            params["model"] = self.model
            if self.categories:
                cond.append("has({categories:Array(String)}, category)")
                params["categories"] = self.categories
            if self.only_complaints:
                cond.append("is_complaint = 1")
        return (" AND ".join(cond) if cond else "1"), params
