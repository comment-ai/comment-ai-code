"""Синтетические посты для аугментации обучающего набора (задача 3).

Тексты написаны вручную (Claude) по правилам docs/labeling-guide.md: ~160 жалоб по всем категориям
(в реальных данных их мало, особенно ЖКХ и шума) и ~100 «трудных» не-жалоб — ДТП, нарушения ПДД,
официальные новости, афиши, — на которых ошибалась LLM-предразметка.

Только для ОБУЧЕНИЯ классификаторов: в ClickHouse, статистику набора данных, объём и аналитику задач
1–7 не попадают; модели оцениваются только на реальном золотом наборе. group_id = 0, screen_name = synthetic.

    python -m nlp.synthetic.build --out data/labeling/train_synthetic.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..labels import CSV_ENCODING, categories
from .complaints import COMPLAINTS
from .negatives import NEGATIVES


def build() -> pd.DataFrame:
    cats = categories()
    rows = []
    for comp, items in ((1, COMPLAINTS), (0, NEGATIVES)):
        for text, cs in items:
            cl = [c for c in cs.split(",") if c]
            unknown = set(cl) - set(cats)
            if unknown:
                raise ValueError(f"неизвестные категории {unknown} в «{text[:40]}…»")
            rows.append({"text": text, "is_complaint": comp, **{c: int(c in cl) for c in cats}})
    df = pd.DataFrame(rows)
    if df.text.duplicated().any():
        raise ValueError(f"дубли: {df[df.text.duplicated()].text.tolist()}")
    df = df.sample(frac=1, random_state=7).reset_index(drop=True)
    df.insert(0, "group_id", 0)
    df.insert(1, "post_id", range(1, len(df) + 1))
    df.insert(2, "screen_name", "synthetic")
    df["checked"], df["note"], df["reviewer"] = 1, "synthetic", "claude"
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/labeling/train_synthetic.csv"))
    args = ap.parse_args()
    df = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding=CSV_ENCODING)
    print(f"{args.out}: {len(df)} постов, жалоб {int(df.is_complaint.sum())}")


if __name__ == "__main__":
    main()
