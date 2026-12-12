"""Задача 1. Динамика и распределение жалоб по категориям во времени (часы, дни недели, месяцы/сезоны).

    python -m tasks.t1_dynamics [--model keywords] [--all-posts]
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from vkcity import db  # noqa: E402

WEEKDAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
SEASONS = {12: "зима", 1: "зима", 2: "зима", 3: "весна", 4: "весна", 5: "весна",
           6: "лето", 7: "лето", 8: "лето", 9: "осень", 10: "осень", 11: "осень"}


def run(posts: pd.DataFrame, only_complaints: bool = True) -> dict[str, pd.DataFrame]:
    df = db.explode_categories(posts)
    if only_complaints:
        df = df[df["is_complaint"] == 1]
    ts = pd.to_datetime(df["created_at"])
    df = df.assign(hour=ts.dt.hour, weekday=ts.dt.day_of_week, month=ts.dt.strftime("%Y-%m"),
                   season=ts.dt.month.map(SEASONS))
    tables = {
        "by_hour": pd.crosstab(df["category"], df["hour"]),
        "by_weekday": pd.crosstab(df["category"], df["weekday"]).rename(columns=dict(enumerate(WEEKDAYS))),
        "by_month": pd.crosstab(df["month"], df["category"]),
        "by_season": pd.crosstab(df["category"], df["season"]),
    }
    # Доли внутри категории — чтобы сравнивать профили категорий разного размера
    tables["by_hour_share"] = tables["by_hour"].div(tables["by_hour"].sum(axis=1), axis=0).round(4)
    return tables


def plot(tables: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for ax, key in zip(axes, ["by_hour_share", "by_weekday"]):
        t = tables[key]
        im = ax.imshow(t.values, aspect="auto", cmap="Blues")
        ax.set_yticks(range(len(t.index)), t.index)
        ax.set_xticks(range(len(t.columns)), t.columns)
        ax.set_title("Доля жалоб категории по часам" if key == "by_hour_share" else "Жалобы по дням недели")
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(db.report_path("t1_heatmaps.png"), dpi=150)

    ax = tables["by_month"].plot(figsize=(12, 5), marker="o", title="Жалобы по месяцам")
    ax.figure.tight_layout()
    ax.figure.savefig(db.report_path("t1_by_month.png"), dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="keywords")
    ap.add_argument("--all-posts", action="store_true", help="считать все посты, а не только жалобы")
    args = ap.parse_args()
    tables = run(db.posts(args.model), only_complaints=not args.all_posts)
    for name, t in tables.items():
        t.to_csv(db.report_path(f"t1_{name}.csv"))
    plot(tables)
    print(tables["by_weekday"])
    print(f"Результаты: {db.REPORTS}")


if __name__ == "__main__":
    main()
