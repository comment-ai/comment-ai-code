"""Задача 7. Проверка гипотез о различии обращений в будни и выходные.

H1: распределение жалоб по категориям в будни и выходные одинаково (χ² на таблице сопряжённости, Cramér's V).
H2: доля жалоб среди всех постов дня одинакова в будни и выходные (U-критерий Манна–Уитни по дням).
H3: резонанс жалоб (число комментариев) одинаков в будни и выходные (Манна–Уитни по постам).

Абсолютное число постов сравнивать нельзя: в выходные паблики публикуют в ~2,5 раза меньше (этап 1),
поэтому сравниваются доли и распределения. Уровень значимости — 0.05.

    python -m tasks.t7_weekday_weekend [--model keywords]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from vkcity import db

ALPHA = 0.05


@dataclass
class TestResult:
    name: str
    statistic: float
    p_value: float
    effect: str
    n: str

    @property
    def verdict(self) -> str:
        return "H0 отвергается — различие значимо" if self.p_value < ALPHA else "нет оснований отвергнуть H0"


def run(posts: pd.DataFrame) -> list[TestResult]:
    df = posts.copy()
    ts = pd.to_datetime(df["created_at"])
    df["weekend"] = ts.dt.day_of_week >= 5
    df["day"] = ts.dt.date
    results: list[TestResult] = []

    complaints = db.explode_categories(df[df["is_complaint"] == 1])
    table = pd.crosstab(complaints["weekend"], complaints["category"])
    table = table.loc[:, table.sum() >= 5]  # χ² некорректен на почти пустых категориях
    if table.shape[0] == 2 and table.shape[1] >= 2:
        chi2, p, dof, _ = stats.chi2_contingency(table)
        v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
        results.append(TestResult("H1: категории жалоб (χ²)", chi2, p, f"Cramér's V = {v:.3f}, dof = {dof}",
                                  f"{int(table.values.sum())} жалоб"))

    daily = df.groupby(["day", "weekend"])["is_complaint"].mean().reset_index()
    wd, we = daily.loc[~daily["weekend"], "is_complaint"], daily.loc[daily["weekend"], "is_complaint"]
    if len(wd) and len(we):
        u, p = stats.mannwhitneyu(wd, we, alternative="two-sided")
        results.append(TestResult("H2: доля жалоб за день (Манн–Уитни)", u, p,
                                  f"медиана будни = {wd.median():.3f}, выходные = {we.median():.3f}",
                                  f"{len(wd)} будних / {len(we)} выходных дней"))

    c = df[df["is_complaint"] == 1]
    wd, we = c.loc[~c["weekend"], "comments"], c.loc[c["weekend"], "comments"]
    if len(wd) and len(we):
        u, p = stats.mannwhitneyu(wd, we, alternative="two-sided")
        r = 1 - 2 * u / (len(wd) * len(we))  # ранговая бисериальная корреляция
        results.append(TestResult("H3: комментарии к жалобам (Манн–Уитни)", u, p,
                                  f"rank-biserial r = {r:.3f}", f"{len(wd)} / {len(we)} жалоб"))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="keywords")
    args = ap.parse_args()
    results = run(db.posts(args.model))
    lines = [f"Модель разметки: {args.model}, α = {ALPHA}", ""]
    for r in results:
        lines += [r.name, f"  статистика = {r.statistic:.3f}, p = {r.p_value:.4g}", f"  {r.effect}; n: {r.n}",
                  f"  → {r.verdict}", ""]
    text = "\n".join(lines)
    db.report_path("t7_hypotheses.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
