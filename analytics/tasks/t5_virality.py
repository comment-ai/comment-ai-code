"""Задача 5. Прогноз резонансности жалобы по первичным признакам публикации.

Целевая переменная: пост входит в верхние 10 % по числу комментариев в своём паблике
(нормировка по паблику убирает влияние размера аудитории).
Признаки — только то, что известно в момент публикации: время, длина текста, вложения, категория,
признак жалобы, пост от читателя, размер аудитории. Лайки/просмотры не используются — это утечка цели.
Разбиение по времени: обучение на ранних 80 % постов, проверка на поздних 20 %.

Развитие: признаки первых минут/часов из vk.post_stats_history (сбор в режиме --every-minutes),
текстовые эмбеддинги, CatBoost/LightGBM.

    python -m tasks.t5_virality [--model keywords] [--quantile 0.9]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score

from vkcity import db


def features(posts: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(posts["created_at"])
    att = posts["attachment_types"].apply(lambda a: list(a) if a is not None else [])
    cats = posts["categories"].apply(lambda c: list(c) if c is not None else [])
    x = pd.DataFrame({
        "hour": ts.dt.hour,
        "weekday": ts.dt.day_of_week,
        "text_len": posts["text_len"],
        "has_question": posts["text"].str.contains(r"\?", regex=True).astype(int),
        "n_photo": att.apply(lambda a: a.count("photo")),
        "has_video": att.apply(lambda a: int("video" in a)),
        "is_reader_post": posts["is_reader_post"],
        "is_complaint": posts["is_complaint"].fillna(0),
        "log_members": np.log1p(posts["members_count"].fillna(0)),
        "n_categories": cats.apply(len),
    }, index=posts.index)
    for cat in sorted({c for cs in cats for c in cs}):
        x[f"cat_{cat}"] = cats.apply(lambda cs, c=cat: int(c in cs))
    return x


def run(posts: pd.DataFrame, quantile: float = 0.9) -> dict:
    df = posts.sort_values("created_at").reset_index(drop=True)
    threshold = df.groupby("group_id")["comments"].transform(lambda s: s.quantile(quantile))
    y = (df["comments"] > threshold).astype(int)
    x = features(df)
    split = int(len(df) * 0.8)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=42)
    model.fit(x.iloc[:split], y.iloc[:split])
    proba = model.predict_proba(x.iloc[split:])[:, 1]
    y_test = y.iloc[split:]
    result = {"n_train": split, "n_test": len(y_test), "positive_share": round(float(y.mean()), 3)}
    if y_test.nunique() == 2:
        result |= {
            "roc_auc": round(roc_auc_score(y_test, proba), 3),
            "pr_auc": round(average_precision_score(y_test, proba), 3),
            "pr_auc_random": round(float(y_test.mean()), 3),
            "report": classification_report(y_test, (proba >= 0.5).astype(int), zero_division=0),
        }
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="keywords")
    ap.add_argument("--quantile", type=float, default=0.9)
    args = ap.parse_args()
    res = run(db.posts(args.model), args.quantile)
    report = res.pop("report", "")
    text = f"{res}\n\n{report}"
    db.report_path("t5_virality.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
