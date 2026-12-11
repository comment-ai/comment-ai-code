"""Общие вещи для ручной разметки: список меток, чтение и проверка размеченных CSV, метрики."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ID_COLS = ["group_id", "post_id"]


def categories() -> list[str]:
    return list(json.loads((ROOT / "config/categories.json").read_text(encoding="utf-8"))["categories"])


def label_cols() -> list[str]:
    """is_complaint + категории из config/categories.json — колонки, которые заполняют разметчики."""
    return ["is_complaint", *categories()]


CSV_ENCODING = "utf-8-sig"  # UTF-8 с BOM — Excel сам распознаёт кодировку


def read_csv_any(path: str | Path, **kwargs) -> pd.DataFrame:
    """Читает CSV, сохранённый где угодно: UTF-8 (с BOM или без) с запятой — как пишут наши скрипты,
    LibreOffice и Google Таблицы, — или Windows-1251 с «;», как сохраняет русский Excel по кнопке «Сохранить»."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1251"):
        try:
            head = raw.decode(enc).split("\n", 1)[0]
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"{path}: не удалось определить кодировку")
    sep = ";" if head.count(";") > head.count(",") else ","
    return pd.read_csv(path, encoding=enc, sep=sep, **kwargs)


def empty_label_frame(df: pd.DataFrame, with_checked: bool = False) -> pd.DataFrame:
    """with_checked — колонка checked для обучающего пула: разметчик ставит 1, когда проверил строку
    (после предразметки LLM метки уже заполнены, и без этой отметки не отличить проверенное от непроверенного)."""
    out = df[[*ID_COLS, "screen_name", "text"]].copy()
    for c in label_cols():
        out[c] = ""
    if with_checked:
        out["checked"] = ""
    out["note"] = ""
    return out


def read_labeled(path: str | Path, strict: bool = True) -> pd.DataFrame:
    """Читает CSV разметчика. Строки, где ни одна метка не заполнена, считаются неразмеченными и отбрасываются.
    Пустая ячейка в размеченной строке = 0. Любое значение кроме 0/1 — ошибка (strict) или 0."""
    df = read_csv_any(path, dtype={c: str for c in label_cols()}, keep_default_na=False)
    cols = [c for c in label_cols() if c in df.columns]
    raw = df[cols].apply(lambda s: s.str.strip())
    labeled = (raw != "").any(axis=1)
    bad = ~raw.isin(["", "0", "1"])
    if bad.values.any():
        where = [(int(i) + 2, c) for i, c in zip(*np.where(bad.values))][:10]
        msg = f"{path}: в метках допустимы только 0, 1 или пусто; ошибки (строка, колонка): {where}"
        if strict:
            raise ValueError(msg)
        print("ВНИМАНИЕ:", msg)
        raw = raw.where(~bad, "0")
    df = df[labeled].copy()
    df[cols] = raw[labeled].replace("", "0").astype(int)
    for c in label_cols():
        if c not in df.columns:
            df[c] = 0
    df["group_id"] = df["group_id"].astype("int64")
    df["post_id"] = df["post_id"].astype("int64")
    return df


def scores(y_true: np.ndarray, y_pred: np.ndarray, cols: list[str]) -> dict[str, float]:
    """F1 для «жалобы» отдельно и micro/macro F1 по категориям."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    ci = cols.index("is_complaint")
    cat = [i for i, c in enumerate(cols) if c != "is_complaint"]
    yt, yp = y_true[:, cat], y_pred[:, cat]
    return {
        "complaint_f1": round(f1_score(y_true[:, ci], y_pred[:, ci], zero_division=0), 3),
        "categories_micro_f1": round(f1_score(yt, yp, average="micro", zero_division=0), 3),
        "categories_macro_f1": round(f1_score(yt, yp, average="macro", zero_division=0), 3),
        "categories_micro_precision": round(precision_score(yt, yp, average="micro", zero_division=0), 3),
        "categories_micro_recall": round(recall_score(yt, yp, average="micro", zero_division=0), 3),
    }
