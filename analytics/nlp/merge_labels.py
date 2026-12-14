"""Шаг после ручной разметки: собрать файлы разметчиков в один и проверить согласованность.

    python -m nlp.merge_labels gold data/labeling/gold_*.csv  --out data/labeling/gold.csv
    python -m nlp.merge_labels train data/labeling/train_*.csv --out data/labeling/train.csv

gold:  посты, которые размечали несколько человек (overlap), → согласованность (каппа Коэна по парам,
       для каждой метки), итоговая метка — большинством голосов; посты с ничьей по любой метке
       из золотого набора исключаются (их число печатается — это тоже результат для отчёта).
train: объединяет файлы, берёт только строки с checked=1 (проверены человеком); если пост встретился дважды — большинство голосов, ничья → 1.
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd

from vkcity import db

from .labels import CSV_ENCODING, ID_COLS, label_cols, read_labeled


def load_parts(paths: list[Path], require_checked: bool = False) -> pd.DataFrame:
    parts = []
    for p in paths:
        df = read_labeled(p)
        if require_checked and "checked" in df.columns:
            ok = df["checked"].astype(str).str.strip() == "1"
            if (~ok).any():
                print(f"{p}: пропущено {int((~ok).sum())} строк без checked=1 (не проверены человеком)")
            df = df[ok]
        df["annotator"] = p.stem.split("_", 1)[-1].replace(".llm", "")
        parts.append(df)
        print(f"{p}: размечено {len(df)}")
    return pd.concat(parts, ignore_index=True)


def agreement(all_labels: pd.DataFrame) -> pd.DataFrame:
    """Каппа Коэна для каждой метки, усреднённая по парам разметчиков на общих постах."""
    from sklearn.metrics import cohen_kappa_score

    rows = []
    annotators = sorted(all_labels["annotator"].unique())
    for col in label_cols():
        kappas, n_common = [], 0
        for a, b in combinations(annotators, 2):
            x = all_labels[all_labels["annotator"] == a].set_index(ID_COLS)[col]
            y = all_labels[all_labels["annotator"] == b].set_index(ID_COLS)[col]
            common = x.index.intersection(y.index)
            if len(common) < 5:
                continue
            xa, ya = x.loc[common], y.loc[common]
            n_common = max(n_common, len(common))
            # если оба поставили одно и то же значение везде, каппа не определена — считаем полным согласием
            kappas.append(1.0 if xa.nunique() == 1 and ya.nunique() == 1 and (xa == ya).all()
                          else cohen_kappa_score(xa, ya))
        if kappas:
            rows.append({"label": col, "kappa_mean": round(sum(kappas) / len(kappas), 3),
                         "kappa_min": round(min(kappas), 3), "pairs": len(kappas), "common_posts": n_common})
    return pd.DataFrame(rows)


def majority(all_labels: pd.DataFrame, drop_ties: bool) -> tuple[pd.DataFrame, int]:
    cols = label_cols()
    meta = all_labels.groupby(ID_COLS, as_index=False)[["screen_name", "text"]].first()
    votes = all_labels.groupby(ID_COLS)[cols].agg(["sum", "count"])
    out = meta.set_index(ID_COLS)
    tie_any = pd.Series(False, index=votes.index)
    for c in cols:
        s, n = votes[(c, "sum")], votes[(c, "count")]
        tie = 2 * s == n
        tie_any |= tie & (n > 1)
        out[c] = ((2 * s > n) | tie).astype(int)
    out["n_annotators"] = votes[(cols[0], "count")]
    n_ties = int(tie_any.sum())
    if drop_ties:
        out = out[~tie_any.reindex(out.index, fill_value=False)]
    return out.reset_index(), n_ties


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["gold", "train"])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    labels = load_parts(args.files, require_checked=args.kind == "train")
    if args.kind == "gold":
        agr = agreement(labels)
        if not agr.empty:
            print("\nСогласованность разметчиков (каппа Коэна; >0.6 — хорошо, >0.8 — отлично):")
            print(agr.to_string(index=False))
            agr.to_csv(db.report_path("t3_annotator_agreement.csv"), index=False)
    merged, ties = majority(labels, drop_ties=args.kind == "gold")
    merged.to_csv(args.out, index=False, encoding=CSV_ENCODING)
    print(f"\n{args.out}: {len(merged)} постов"
          + (f", исключено из-за ничьей: {ties}" if args.kind == "gold" else ""))
    print("Распределение меток:", merged[label_cols()].sum().to_dict())


if __name__ == "__main__":
    main()
