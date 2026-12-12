"""Синтетические таблицы в формате витрины — чтобы проверять задачи без запущенного ClickHouse."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "ingest"))

from app.categorize import KeywordCategorizer  # noqa: E402

TEMPLATES = [
    "Опять огромная яма на дороге у дома {n}, когда уже починят асфальт?",
    "Третий день нет горячей воды, управляющая компания не отвечает. Куда жаловаться?",
    "Мусорные баки переполнены, вывоз не приезжает уже неделю, антисанитария",
    "Автобус {n} не ходит с утра, на остановке толпа, интервал час",
    "Во дворе сломали детскую площадку, сколько можно",
    "Сегодня в парке прошёл концерт, было много людей и хорошая погода",
    "Продаю велосипед в хорошем состоянии, недорого, пишите в личку",
    "Припарковался на газоне прямо у подъезда, эвакуатор не приезжает",
]


@pytest.fixture(scope="session")
def posts() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    kw = KeywordCategorizer.from_file(ROOT.parent / "config" / "categories.json")
    groups = [(1, "pub_a", "", 100_000), (2, "pub_b", "Приморский", 20_000), (3, "pub_c", "Невский", 15_000)]
    rows = []
    start = datetime(2026, 3, 1)
    for i in range(600):
        gid, screen, district, members = groups[i % 3]
        text = TEMPLATES[rng.integers(len(TEMPLATES))].format(n=rng.integers(1, 200))
        lbl = kw.label(text)
        created = start + timedelta(minutes=int(rng.integers(0, 60 * 24 * 180)))
        rows.append({
            "group_id": gid, "post_id": i, "created_at": pd.Timestamp(created, tz="Europe/Moscow"),
            "text": text, "text_len": len(text), "author_id": int(rng.integers(1, 50)),
            "is_reader_post": int(rng.random() < 0.3), "likes": int(rng.poisson(20)), "reposts": int(rng.poisson(2)),
            "views": int(rng.poisson(5000)), "comments": int(rng.negative_binomial(2, 0.1)),
            "is_ad": 0, "is_repost": 0, "attachment_types": ["photo"] * int(rng.integers(0, 3)),
            "screen_name": screen, "group_name": screen, "city": "Санкт-Петербург", "district": district,
            "kind": "district" if district else "city", "members_count": members,
            "categories": lbl.categories, "is_complaint": int(lbl.is_complaint), "sentiment": "",
        })
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def comments() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows, cid = [], 0
    for post_id in range(100):
        roots = []
        for _ in range(int(rng.integers(1, 8))):
            cid += 1
            author = int(rng.integers(1, 40))
            is_reply = roots and rng.random() < 0.6
            root = int(rng.choice(roots)) if is_reply else 0
            rows.append({"group_id": 1, "post_id": post_id, "comment_id": cid, "thread_root_id": root,
                         "reply_to_comment": root, "author_id": author,
                         "reply_to_user": int(rng.integers(1, 40)) if is_reply and rng.random() < 0.7 else 0,
                         "created_at": pd.Timestamp("2026-03-01", tz="Europe/Moscow"), "text": "x", "likes": 0})
            if not is_reply:
                roots.append(cid)
    return pd.DataFrame(rows)
