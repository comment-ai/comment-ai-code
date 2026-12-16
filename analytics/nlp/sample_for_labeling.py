"""Шаг 1 задачи 3: выборка постов для ручной разметки, разложенная по разметчикам.

Создаёт в --out-dir:
  gold_<имя>.csv   «золотой» набор — размечается ТОЛЬКО вручную, без подсказок LLM; на нём сравниваются все модели.
                   Первые --overlap постов золотого набора получают все разметчики — по ним считается согласованность.
  train_<имя>.csv  обучающий пул — его можно предразметить LLM (nlp/llm_label.py), а людям останется проверить.
Посты в gold и train не пересекаются.

    python -m nlp.sample_for_labeling --annotators andrey,kostya,stas,katya --gold 300 --overlap 60 --pool 1600

Вторая порция (из новых пабликов, без уже размеченных постов):
    python -m nlp.sample_for_labeling --annotators andrey,kostya,stas,katya --gold 200 --overlap 40 --pool 1000 \
        --batch b2 --exclude-groups spb_today,o_st.petersburg --exclude "data/labeling/*.csv"
Файлы получат суффикс: gold_<имя>_b2.csv, train_<имя>_b2.csv — маски gold_*.csv / train_*.csv их подхватят.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

from vkcity import db

from .labels import CSV_ENCODING, ID_COLS, empty_label_frame, read_csv_any


def draw(posts: pd.DataFrame, n: int, keyword_share: float, seed: int) -> pd.DataFrame:
    """Равномерно по пабликам, с перекосом к постам, где словарь что-то нашёл (иначе жалоб будет мало)."""
    has_kw = posts["categories"].apply(lambda c: c is not None and len(c) > 0)
    n_kw = int(n * keyword_share)

    def per_group(df: pd.DataFrame, k: int) -> pd.DataFrame:
        if df.empty or k <= 0:
            return df.head(0)
        quota = max(1, k // max(df["group_id"].nunique(), 1))
        parts = [g.sample(min(len(g), quota), random_state=seed) for _, g in df.groupby("group_id")]
        picked = pd.concat(parts)
        rest = df.drop(picked.index)
        if len(picked) < k and len(rest):  # добираем, если в мелких пабликах не хватило постов
            picked = pd.concat([picked, rest.sample(min(len(rest), k - len(picked)), random_state=seed)])
        return picked.head(k)

    kw = per_group(posts[has_kw], n_kw)
    other = per_group(posts[~has_kw], n - len(kw))
    return pd.concat([kw, other]).sample(frac=1, random_state=seed)


def exclude(posts: pd.DataFrame, groups: list[str], files: list[str]) -> pd.DataFrame:
    """Убирает посты из указанных пабликов и уже попавшие в любые файлы разметки."""
    out = posts
    if groups:
        out = out[~out["screen_name"].str.lower().isin([g.lower() for g in groups])]
    seen = set()
    for pattern in files:
        for f in glob.glob(pattern):
            d = read_csv_any(f, usecols=ID_COLS, dtype=str)
            seen |= set(zip(d["group_id"].astype("int64"), d["post_id"].astype("int64")))
    if seen:
        keys = list(zip(out["group_id"].astype("int64"), out["post_id"].astype("int64")))
        out = out[[k not in seen for k in keys]]
    return out


def split(posts: pd.DataFrame, annotators: list[str], gold: int, overlap: int, pool: int,
          keyword_share: float = 0.6, seed: int = 1) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    posts = posts[(posts["text_len"] >= 20) & (posts["is_ad"] == 0)].drop_duplicates(["group_id", "post_id"])
    sample = draw(posts, gold + pool, keyword_share, seed).reset_index(drop=True)
    gold_df, pool_df = sample.iloc[:gold], sample.iloc[gold:]
    shared, own = gold_df.iloc[:overlap], gold_df.iloc[overlap:]

    gold_parts, train_parts = {}, {}
    for i, name in enumerate(annotators):
        mine = pd.concat([shared, own.iloc[i::len(annotators)]]).sample(frac=1, random_state=seed + i)
        gold_parts[name] = empty_label_frame(mine)
        train_parts[name] = empty_label_frame(pool_df.iloc[i::len(annotators)], with_checked=True)
    return gold_parts, train_parts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotators", required=True, help="имена через запятую, латиницей")
    ap.add_argument("--gold", type=int, default=300)
    ap.add_argument("--overlap", type=int, default=60, help="сколько золотых постов размечают все")
    ap.add_argument("--pool", type=int, default=1600)
    ap.add_argument("--keyword-share", type=float, default=0.6)
    ap.add_argument("--out-dir", type=Path, default=Path("data/labeling"))
    ap.add_argument("--batch", default="", help="суффикс порции, например b2")
    ap.add_argument("--exclude-groups", default="", help="screen_name через запятую — не брать посты из них")
    ap.add_argument("--exclude", action="append", default=[], help="маска CSV с уже размеченными постами (можно несколько)")
    args = ap.parse_args()

    names = [a.strip() for a in args.annotators.split(",") if a.strip()]
    posts = exclude(db.posts("keywords"), [g for g in args.exclude_groups.split(",") if g], args.exclude)
    print(f"Постов-кандидатов: {len(posts)} из {posts['group_id'].nunique()} пабликов")
    gold_parts, train_parts = split(posts, names, args.gold, args.overlap, args.pool, args.keyword_share)
    sfx = f"_{args.batch}" if args.batch else ""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        gold_parts[name].to_csv(args.out_dir / f"gold_{name}{sfx}.csv", index=False, encoding=CSV_ENCODING)
        train_parts[name].to_csv(args.out_dir / f"train_{name}{sfx}.csv", index=False, encoding=CSV_ENCODING)
        print(f"{name}: gold {len(gold_parts[name])}, train {len(train_parts[name])}")
    print(f"Файлы в {args.out_dir}. Правила разметки — docs/labeling-guide.md")


if __name__ == "__main__":
    main()
