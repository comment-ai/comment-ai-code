"""Сравнение всех моделей разметки на золотом наборе (центральный результат задачи 3).

Любая модель, записавшая метки в vk.post_labels (keywords, tfidf-logreg-v1, llm-..., rubert-v1),
оценивается одинаково: на постах золотого набора, которых она не видела при обучении.

    python -m nlp.evaluate data/labeling/gold.csv --models keywords tfidf-logreg-v1 llm-qwen14b rubert-v1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from vkcity import db

from .labels import ID_COLS, label_cols, read_csv_any, scores


def predictions_matrix(gold: pd.DataFrame, pred: pd.DataFrame) -> tuple[np.ndarray, int]:
    """pred: group_id, post_id, categories (list), is_complaint → матрица в порядке колонок label_cols()."""
    cols = label_cols()
    p = pred.set_index(ID_COLS)
    covered = 0
    rows = []
    for gid, pid in gold[ID_COLS].itertuples(index=False):
        if (gid, pid) in p.index:
            r = p.loc[(gid, pid)]
            cats = list(r["categories"]) if r["categories"] is not None else []
            rows.append([int(r["is_complaint"])] + [int(c in cats) for c in cols[1:]])
            covered += 1
        else:
            rows.append([0] * len(cols))  # модель не разметила пост — считаем, что ничего не нашла
    return np.array(rows), covered


def evaluate(gold: pd.DataFrame, preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    cols = label_cols()
    y_true = gold[cols].values
    rows = []
    for model, pred in preds.items():
        y_pred, covered = predictions_matrix(gold, pred)
        rows.append({"model": model, "covered": f"{covered}/{len(gold)}", **scores(y_true, y_pred, cols)})
    return pd.DataFrame(rows)


def per_category(gold: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    from sklearn.metrics import precision_recall_fscore_support

    cols = label_cols()
    y_pred, _ = predictions_matrix(gold, pred)
    p, r, f, s = precision_recall_fscore_support(gold[cols].values, y_pred, zero_division=0)
    return pd.DataFrame({"label": cols, "precision": p.round(3), "recall": r.round(3), "f1": f.round(3), "support": s})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gold", type=Path)
    ap.add_argument("--models", nargs="+", default=["keywords"])
    args = ap.parse_args()

    gold = read_csv_any(args.gold)
    preds = {}
    for m in args.models:
        preds[m] = db.query_df(
            "SELECT group_id, post_id, categories, is_complaint FROM vk.post_labels FINAL WHERE model = {m:String}",
            {"m": m})
    table = evaluate(gold, preds)
    table.to_csv(db.report_path("t3_model_comparison.csv"), index=False)
    print(f"Золотой набор: {len(gold)} постов\n")
    print(table.to_string(index=False))
    for m, pred in preds.items():
        detail = per_category(gold, pred)
        detail.to_csv(db.report_path(f"t3_per_category_{m}.csv"), index=False)
    best = table.sort_values("categories_micro_f1", ascending=False).iloc[0]["model"]
    print(f"\nЛучшая по micro-F1 категорий: {best}. Детализация по категориям — reports/t3_per_category_*.csv")


if __name__ == "__main__":
    main()
