"""Задача 2. Сравнение профиля проблематики и активности жителей между районами.

Район берётся из config/sources.csv (в VK такого поля нет), поэтому нужны районные паблики.
- профиль: доля каждой категории среди жалоб района;
- активность: жалоб и комментариев на 1000 подписчиков, медиана комментариев к жалобе;
- χ²: отличаются ли профили районов; стандартизованные остатки показывают, чего в районе «больше нормы» (|r| > 2).

    python -m tasks.t2_districts [--model keywords]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from vkcity import db


def run(posts: pd.DataFrame) -> dict[str, pd.DataFrame | float]:
    df = posts.copy()
    df["district"] = df["district"].replace("", "(общегородские)").fillna("(общегородские)")
    complaints = db.explode_categories(df[df["is_complaint"] == 1])

    counts = pd.crosstab(complaints["district"], complaints["category"])
    profile = counts.div(counts.sum(axis=1), axis=0).round(3)

    members = df.groupby("district")["members_count"].max().clip(lower=1)
    per_post = df[df["is_complaint"] == 1].groupby("district")
    activity = pd.DataFrame({
        "complaints": per_post.size(),
        "complaints_per_1k": (per_post.size() / members * 1000).round(3),
        "comments_per_1k": (per_post["comments"].sum() / members * 1000).round(2),
        "median_comments": per_post["comments"].median(),
    }).fillna(0)

    out: dict[str, pd.DataFrame | float] = {"counts": counts, "profile": profile, "activity": activity}
    sub = counts.loc[counts.sum(axis=1) >= 10, counts.sum() >= 5]
    if sub.shape[0] >= 2 and sub.shape[1] >= 2:
        chi2, p, _, expected = stats.chi2_contingency(sub)
        out["chi2"], out["p_value"] = float(chi2), float(p)
        out["residuals"] = ((sub - expected) / np.sqrt(expected)).round(2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="keywords")
    args = ap.parse_args()
    res = run(db.posts(args.model))
    for name, value in res.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(db.report_path(f"t2_{name}.csv"))
    print(res["profile"], res["activity"], sep="\n\n")
    if "p_value" in res:
        print(f"\nχ² = {res['chi2']:.2f}, p = {res['p_value']:.4g}")


if __name__ == "__main__":
    main()
