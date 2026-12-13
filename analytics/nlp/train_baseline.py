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
