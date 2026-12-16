"""Выявляет скрытые темы публикаций с помощью TF-IDF, NMF и кластеризации.

Из корня репозитория после установки analytics/requirements.txt:

    python -m analytics.nlp.topic_model --csv posts.csv --topics 8 --clusters 6
    python -m analytics.nlp.topic_model --topics 8 --clusters 6

CSV содержит group_id, post_id и text. Без --csv читаются публикации из ClickHouse
с настройками CLICKHOUSE_HOST, CLICKHOUSE_HTTP_PORT, CLICKHOUSE_USER,
CLICKHOUSE_PASSWORD и CLICKHOUSE_DB.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .labels import CSV_ENCODING, ID_COLS, read_csv_any


STOP_WORDS = sorted(
    "это как что для или его она они оно уже еще при над под так там где кто "
    "чем был была были быть есть если когда только весь всех нас наш "
    "вам ваш вас себя свой тут вот про без после перед между также такой "
    "можно очень тоже который которая которые".split()
)
URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
VK_LINK = re.compile(r"\[(?:id|club|public|event)\d+\|([^\]\n]+)\]", re.IGNORECASE)


def clean(text: str) -> str:
    return VK_LINK.sub(r"\1", URL.sub(" ", text)).lower().replace("ё", "е")


def model_topics(posts, n_topics: int, n_clusters: int, top_terms: int, seed: int):
    posts = posts.dropna(subset=[*ID_COLS, "text"]).drop_duplicates(ID_COLS)
    posts = posts.sort_values(ID_COLS).reset_index(drop=True)
    vectorizer = TfidfVectorizer(
        preprocessor=clean,
        token_pattern=r"(?u)\b[а-яa-z]{3,}\b",
        stop_words=STOP_WORDS,
        ngram_range=(1, 2),
        max_features=30_000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(posts["text"])
    usable = matrix.getnnz(axis=1) > 0
    matrix = matrix[usable]
    if n_topics > min(matrix.shape) or n_clusters > matrix.shape[0]:
        raise ValueError("Недостаточно публикаций или терминов. Уменьшите --topics и --clusters.")

    model = NMF(n_components=n_topics, init="nndsvda", random_state=seed, max_iter=400)
    weights = model.fit_transform(matrix)
    assigned = weights.sum(axis=1) > 0
    shares = normalize(weights[assigned], norm="l1")
    if len(shares) < n_clusters:
        raise ValueError("Недостаточно публикаций с ненулевыми весами тем. Уменьшите --clusters.")

    clusters = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    cluster_ids = clusters.fit_predict(shares)
    topic_ids = shares.argmax(axis=1)
    assignments = posts.loc[usable, ID_COLS].iloc[np.flatnonzero(assigned)].copy()
    assignments["topic_id"] = topic_ids
    assignments["topic_weight"] = shares.max(axis=1)
    assignments["cluster_id"] = cluster_ids

    terms = vectorizer.get_feature_names_out()
    topic_rows = []
    for index, components in enumerate(model.components_):
        ranked = np.argsort(-components, kind="stable")[:top_terms]
        keywords = terms[ranked[components[ranked] > 0]]
        topic_rows.append({
            "topic_id": index,
            "terms": ", ".join(keywords),
            "posts": int(np.count_nonzero(topic_ids == index)),
        })
    return assignments, topic_rows


def main() -> None:
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("data/topics"))
    parser.add_argument("--topics", type=int, default=8)
    parser.add_argument("--clusters", type=int, default=6)
    parser.add_argument("--top-terms", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.topics, args.clusters, args.top_terms) < 1:
        parser.error("--topics, --clusters и --top-terms должны быть положительными")

    try:
        if args.csv:
            posts = read_csv_any(args.csv, usecols=[*ID_COLS, "text"], dtype=str)
        else:
            from api.app.db import client

            posts = client().query_df("SELECT group_id, post_id, text FROM posts FINAL")
        assignments, topics = model_topics(posts, args.topics, args.clusters, args.top_terms, args.seed)
    except ValueError as exc:
        parser.error(str(exc))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(args.out_dir / "post_topics.csv", index=False, encoding=CSV_ENCODING)
    pd.DataFrame(topics).to_csv(args.out_dir / "topics.csv", index=False, encoding=CSV_ENCODING)
    clusters = assignments.groupby(["cluster_id", "topic_id"]).size().rename("posts").reset_index()
    clusters.to_csv(args.out_dir / "clusters.csv", index=False, encoding=CSV_ENCODING)
    print(f"Публикаций с определённой темой: {len(assignments)} из {len(posts)}. Отчёты: {args.out_dir}")


if __name__ == "__main__":
    main()
