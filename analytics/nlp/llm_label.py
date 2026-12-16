"""Разметка постов локальной LLM через LM Studio (OpenAI-совместимый API). Данные не покидают компьютер.

Два применения:
1) предразметка обучающего пула — люди потом только проверяют и исправляют:
       python -m nlp.llm_label data/labeling/train_*.csv --in-place
2) LLM как отдельная модель для сравнения в задаче 3 — размечаем золотой набор и пишем в vk.post_labels:
       python -m nlp.llm_label data/labeling/gold.csv --out data/labeling/gold_llm.csv --write-model llm-qwen14b
   (золотой файл не изменяется; дальше nlp.evaluate сравнит все модели).

LM Studio: загрузите instruct-модель (например, Qwen2.5-14B-Instruct Q4), включите Developer → Start Server.
Из WSL сервер Windows не виден как localhost — либо включите в LM Studio «Serve on Local Network» и задайте
LMSTUDIO_URL=http://<IP Windows>:1234/v1, либо включите в WSL networkingMode=mirrored.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .labels import CSV_ENCODING, categories, label_cols, read_csv_any

SYSTEM_PROMPT = """Ты размечаешь посты из городских пабликов Санкт-Петербурга во ВКонтакте.
Верни JSON строго по схеме.
is_complaint = true, только если автор (житель) сообщает о конкретной городской проблеме или выражает недовольство ею:
яма, нет воды, не вывезли мусор, не ходит автобус, шум стройки ночью и т. п.
НЕ жалобы: новости и официальные сообщения, реклама, объявления (продам, ищу, отдам), поздравления,
вопросы без проблемы («где купить…»), благодарности.
categories — темы поста из списка (можно несколько или ни одной), независимо от того, жалоба ли это:
{cats}
sentiment — общая тональность текста: negative, neutral или positive."""


def build_schema(cats: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "is_complaint": {"type": "boolean"},
            "categories": {"type": "array", "items": {"type": "string", "enum": cats}},
            "sentiment": {"type": "string", "enum": ["negative", "neutral", "positive"]},
        },
        "required": ["is_complaint", "categories", "sentiment"],
        "additionalProperties": False,
    }


def parse_answer(content: str, cats: list[str]) -> dict:
    """Ответ модели → нормализованная метка. Терпит ```json-обёртку и лишний текст вокруг JSON."""
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        raise ValueError(f"в ответе нет JSON: {content[:200]!r}")
    data = json.loads(m.group(0))
    got = [c for c in data.get("categories", []) if c in cats]
    sentiment = str(data.get("sentiment", "")).lower()
    return {
        "is_complaint": bool(data.get("is_complaint", False)),
        "categories": list(dict.fromkeys(got)),
        "sentiment": sentiment if sentiment in {"negative", "neutral", "positive"} else "",
    }


class LMStudio:
    def __init__(self, base_url: str, model: str | None, timeout: float = 180,
                 max_tokens: int = 512, no_think: bool = False):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.no_think = no_think
        # LM Studio всегда локальная: идём напрямую, мимо системного прокси (VPN-клиенты часто его включают,
        # и тогда запрос к localhost уходит в прокси и возвращается 503)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.cats = categories()
        self.schema = build_schema(self.cats)
        self.system = SYSTEM_PROMPT.format(cats=", ".join(self.cats))
        self.model = model or self._first_model()

    def _request(self, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.base_url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            raise urllib.error.URLError(f"HTTP {e.code} от {self.base_url + path}: {body}") from e

    def _first_model(self) -> str:
        models = self._request("/models").get("data", [])
        chat = [m["id"] for m in models if "embed" not in m["id"].lower()]
        if not chat:
            raise RuntimeError("В LM Studio не загружена ни одна модель")
        return chat[0]

    def label(self, text: str, retries: int = 3) -> dict:
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": self.system},
                         {"role": "user", "content": f"Пост:\n{text[:3000]}" + ("\n/no_think" if self.no_think else "")}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "post_label", "strict": True, "schema": self.schema}},
        }
        last: Exception | None = None
        for attempt in range(retries):
            payload["max_tokens"] = self.max_tokens * (attempt + 1)  # если не хватило — даём больше
            try:
                resp = self._request("/chat/completions", payload)
                msg = resp["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                if not content:
                    hint = " — модель рассуждала и не успела ответить" if msg.get("reasoning_content") or \
                        resp["choices"][0].get("finish_reason") == "length" else ""
                    raise ValueError(f"пустой ответ{hint}; отключите thinking в LM Studio или увеличьте --max-tokens")
                return parse_answer(content, self.cats)
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as e:
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"LLM не ответила после {retries} попыток: {last}")


def label_frame(df: pd.DataFrame, llm: LMStudio, workers: int = 1, progress: bool = True) -> pd.DataFrame:
    """Заполняет колонки меток подсказками LLM; добавляет llm_sentiment и llm_error."""
    texts = df["text"].fillna("").astype(str).tolist()
    t0, done = time.monotonic(), 0
    results: list[dict | None] = [None] * len(texts)

    def one(i: int):
        try:
            return i, llm.label(texts[i]), ""
        except RuntimeError as e:
            return i, None, str(e)[:200]

    errors = [""] * len(texts)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, res, err in pool.map(one, range(len(texts))):
            results[i], errors[i] = res, err
            done += 1
            if progress and (done % 25 == 0 or done == len(texts)):
                rate = done / (time.monotonic() - t0)
                print(f"  {done}/{len(texts)} ({rate:.2f} текст/с)")

    out = df.copy()
    cols = label_cols()
    for c in cols:
        out[c] = out[c].astype(object) if c in out.columns else pd.Series("", index=out.index, dtype=object)
    for i, res in enumerate(results):
        if res is None:
            continue
        out.at[out.index[i], "is_complaint"] = int(res["is_complaint"])
        for c in cols[1:]:
            out.at[out.index[i], c] = int(c in res["categories"])
    out["llm_sentiment"] = [r["sentiment"] if r else "" for r in results]
    out["llm_error"] = errors
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--in-place", action="store_true", help="перезаписать входные файлы (для train_*.csv)")
    ap.add_argument("--out", type=Path, help="куда писать (только для одного входного файла)")
    ap.add_argument("--write-model", help="также записать метки в vk.post_labels под этим именем модели")
    ap.add_argument("--url", default=os.getenv("LMSTUDIO_URL", "http://localhost:1234/v1"))
    ap.add_argument("--model", help="id модели в LM Studio (по умолчанию — первая загруженная)")
    ap.add_argument("--workers", type=int, default=1, help="параллельных запросов (если в LM Studio включено несколько слотов)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--no-think", action="store_true", help="отключить рассуждения у Qwen3 (добавляет /no_think)")
    ap.add_argument("--save-every", type=int, default=20, help="сохранять файл после каждых N постов")
    ap.add_argument("--force", action="store_true", help="переразметить и то, что LLM уже разметила")
    args = ap.parse_args()
    # PowerShell и cmd не раскрывают маски — делаем это сами
    expanded = []
    for p in args.inputs:
        matches = sorted(glob.glob(str(p))) if any(ch in str(p) for ch in "*?[") else [str(p)]
        if not matches:
            ap.error(f"нет файлов по маске {p}")
        expanded += [Path(m) for m in matches]
    args.inputs = expanded
    if args.out and len(args.inputs) > 1:
        ap.error("--out можно указать только для одного входного файла")
    if args.in_place and any(p.name.startswith("gold") for p in args.inputs):
        ap.error("золотой набор нельзя предразмечать на месте — используйте --out")

    llm = LMStudio(args.url, args.model, max_tokens=args.max_tokens, no_think=args.no_think)
    print(f"LM Studio: {args.url}, модель {llm.model}")
    labeled_all = []
    for path in args.inputs:
        target = path if args.in_place else (args.out or path.with_suffix(".llm.csv"))
        # если прошлый запуск прервался, продолжаем с уже сохранённого результата
        resume = not args.in_place and target.exists() and not args.force
        df = read_csv_any(target if resume else path, keep_default_na=False, dtype=str).astype(object)
        for c in ("llm_sentiment", "llm_error", *label_cols()):
            if c not in df.columns:
                df[c] = pd.Series("", index=df.index, dtype=object)
        if args.limit:
            df = df.head(args.limit)
        checked = (df["checked"].astype(str).str.strip() == "1") if "checked" in df.columns else pd.Series(False, index=df.index)
        llm_done = (df["llm_sentiment"] != "") & (df["llm_error"] == "")
        todo = df.index[~checked & (~llm_done if not args.force else True)]
        print(f"{path}: к разметке {len(todo)}"
              + (f", уже проверены человеком {int(checked.sum())}" if checked.any() else "")
              + (f", уже размечены LLM {int((llm_done & ~checked).sum())} (продолжаем; --force — заново)"
                 if (llm_done & ~checked).any() and not args.force else ""))

        t0 = time.monotonic()
        for start in range(0, len(todo), args.save_every):
            idx = todo[start:start + args.save_every]
            part = label_frame(df.loc[idx], llm, args.workers, progress=False)
            for c in part.columns:
                if c not in df.columns:
                    df[c] = pd.Series("", index=df.index, dtype=object)
            df.loc[idx, part.columns] = part.astype(object)
            df.to_csv(target, index=False, encoding=CSV_ENCODING)  # сохраняем после каждой порции — прерывание не теряет работу
            done = start + len(idx)
            rate = done / (time.monotonic() - t0)
            left = (len(todo) - done) / rate / 60 if rate else 0
            print(f"  {done}/{len(todo)} · {rate:.2f} текст/с · осталось ~{left:.0f} мин · "
                  f"ошибок в файле {int((df['llm_error'] != '').sum())}")
        if not len(todo):
            df.to_csv(target, index=False, encoding=CSV_ENCODING)
        n_err = int((df["llm_error"] != "").sum())
        print(f"  → {target}: {time.monotonic() - t0:.0f} с, ошибок {n_err}"
              + (" (запустите ту же команду ещё раз — повторятся только ошибочные)" if n_err else ""))
        labeled_all.append(df[(df["llm_error"] == "") & (df["llm_sentiment"] != "")])

    if args.write_model:
        from vkcity import db

        all_df = pd.concat(labeled_all)
        cats = label_cols()[1:]
        to_db = pd.DataFrame({
            "group_id": all_df["group_id"].astype("int64"), "post_id": all_df["post_id"].astype("int64"),
            "categories": [[c for c in cats if int(r[c]) == 1] for _, r in all_df.iterrows()],
            "is_complaint": all_df["is_complaint"].astype(int), "sentiment": all_df["llm_sentiment"], "score": 1.0,
        })
        db.write_labels(to_db, args.write_model)
        print(f"Записано {len(to_db)} меток в vk.post_labels (model = {args.write_model})")


if __name__ == "__main__":
    main()
