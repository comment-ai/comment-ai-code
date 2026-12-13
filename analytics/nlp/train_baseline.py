"""Шаг 2 задачи 3: классификатор категорий и признака «жалоба» (TF-IDF по символьным n-граммам + логистическая регрессия).

Обучается на проверенном людьми пуле (train.csv после nlp.merge_labels). Если передан --gold, качество
считается на золотом наборе, иначе — на случайных 20 % обучающих данных. Рядом печатается качество словаря.
С --write размечает все посты и пишет в vk.post_labels под именем --model-name.

    python -m nlp.train_baseline data/labeling/train.csv --gold data/labeling/gold.csv [--write]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

from vkcity import db
from vkcity.textnorm import normalize

from .labels import ROOT, label_cols, read_labeled, scores

sys.path.insert(0, str(ROOT / "ingest"))
from app.categorize import KeywordCategorizer  # noqa: E402

THRESHOLD = 0.5


def make_model():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", preprocessor=normalize, ngram_range=(3, 5), min_df=2, max_features=200_000, sublinear_tf=True),
        OneVsRestClassifier(LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0)),
    )


def keyword_matrix(texts: pd.Series, cols: list[str]) -> np.ndarray:
    kw = KeywordCategorizer.from_file(ROOT / "config/categories.json")
    labels = [kw.label(t) for t in texts.fillna("")]
    return np.array([[int(l.is_complaint)] + [int(c in l.categories) for c in cols[1:]] for l in labels])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train_csv", type=Path)
    ap.add_argument("--gold", type=Path, help="золотой набор для честной оценки")
    ap.add_argument("--model-name", default="tfidf-logreg-v1")
    ap.add_argument("--write", action="store_true", help="разметить все посты и записать в ClickHouse")
    args = ap.parse_args()

    cols = label_cols()
    data = read_labeled(args.train_csv)
    rare = [c for c in cols if data[c].sum() < 3]
    if rare:
        print(f"ВНИМАНИЕ: мало примеров (<3) для {rare} — эти метки модель почти не выучит")

    if args.gold:
        train, test = data, read_labeled(args.gold)
        # на всякий случай убираем из обучения посты золотого набора
        train = train.merge(test[["group_id", "post_id"]], how="left", indicator=True)
        train = train[train["_merge"] == "left_only"].drop(columns="_merge")
    else:
        train, test = train_test_split(data, test_size=0.2, random_state=42)

    model = make_model().fit(train["text"], train[cols].values)
    pred = (model.predict_proba(test["text"]) >= THRESHOLD).astype(int)
    print(f"{args.model_name}: обучение {len(train)}, проверка {len(test)} ({'золотой набор' if args.gold else '20 % пула'})")
    print(classification_report(test[cols].values, pred, target_names=cols, zero_division=0))
    ml, kw = scores(test[cols].values, pred, cols), scores(test[cols].values, keyword_matrix(test["text"], cols), cols)
    print(pd.DataFrame([{"model": args.model_name, **ml}, {"model": "keywords", **kw}]).to_string(index=False))

    if args.write:
        model = make_model().fit(train["text"], train[cols].values)
        posts = db.posts("keywords")
        proba = model.predict_proba(posts["text"].fillna(""))
        out = posts[["group_id", "post_id"]].copy()
        out["is_complaint"] = (proba[:, 0] >= THRESHOLD).astype(int)
        out["categories"] = [[c for c, p in zip(cols[1:], row[1:]) if p >= THRESHOLD] for row in proba]
        out["score"] = proba[:, 1:].max(axis=1)
        db.write_labels(out, args.model_name)
        print(f"Записано {len(out)} меток в vk.post_labels (model = {args.model_name})")


if __name__ == "__main__":
    main()
