"""Задача 3 (тональность): дополняет разметку выбранной модели полем sentiment готовой русскоязычной моделью.

По умолчанию — blanchefort/rubert-base-cased-sentiment (NEUTRAL / POSITIVE / NEGATIVE).
Читает строки vk.post_labels для --model и перезаписывает их с заполненным sentiment
(ReplacingMergeTree оставит новую версию).

    pip install -r nlp/requirements-nlp.txt
    python -m nlp.sentiment --model keywords [--limit 1000]
"""
from __future__ import annotations

import argparse

import pandas as pd

from vkcity import db

LABEL_MAP = {"NEUTRAL": "neutral", "POSITIVE": "positive", "NEGATIVE": "negative"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="keywords", help="чью разметку дополнить")
    ap.add_argument("--hf-model", default="blanchefort/rubert-base-cased-sentiment")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    from transformers import pipeline

    clf = pipeline("text-classification", model=args.hf_model, truncation=True, max_length=256)
    labels = db.query_df(
        """
        SELECT l.group_id, l.post_id, l.categories, l.is_complaint, l.score, p.text
        FROM (SELECT * FROM vk.post_labels FINAL WHERE model = {model:String}) AS l
        INNER JOIN (SELECT group_id, post_id, text FROM vk.posts FINAL) AS p
              ON p.group_id = l.group_id AND p.post_id = l.post_id
        """ + (" LIMIT {limit:UInt32}" if args.limit else ""),
        {"model": args.model, **({"limit": args.limit} if args.limit else {})},
    )
    texts = labels["text"].fillna("").str.slice(0, 2000).replace("", ".").tolist()
    preds = clf(texts, batch_size=args.batch_size)
    labels["sentiment"] = [LABEL_MAP.get(p["label"].upper(), p["label"].lower()) for p in preds]
    db.write_labels(labels, args.model)
    print(pd.Series(labels["sentiment"]).value_counts())


if __name__ == "__main__":
    main()
