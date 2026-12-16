"""Baseline-разметка по словарю config/categories.json (model = 'keywords').

Это заведомо грубый классификатор: этап 1 показал, что слова «дорога», «автобус» и т. п. часто встречаются
в новостях и рекламе. Он нужен, чтобы дашборд работал с первого дня, и как baseline для сравнения с ML-моделью.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

MODEL_NAME = "keywords"


def _stem_pattern(stems: list[str]) -> re.Pattern[str]:
    # Основа ищется с начала слова: «ям» найдёт «ямы», но не «приямок».
    parts = sorted({re.escape(s.lower().replace("ё", "е")) for s in stems}, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + ")")


@dataclass(frozen=True)
class Label:
    categories: list[str]
    is_complaint: bool
    score: float


class KeywordCategorizer:
    def __init__(self, categories: dict[str, list[str]], complaint_markers: list[str]):
        self._patterns = {name: _stem_pattern(stems) for name, stems in categories.items() if stems}
        self._complaint = _stem_pattern(complaint_markers) if complaint_markers else None

    @classmethod
    def from_file(cls, path: str | Path) -> "KeywordCategorizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["categories"], data.get("complaint_markers", []))

    def label(self, text: str) -> Label:
        low = text.lower().replace("ё", "е")
        hits = {name: len(p.findall(low)) for name, p in self._patterns.items()}
        cats = [name for name, n in sorted(hits.items(), key=lambda kv: -kv[1]) if n > 0]
        complaint = bool(self._complaint and self._complaint.search(low))
        total = sum(hits.values())
        # score — грубая уверенность: доля совпадений главной категории
        score = (hits[cats[0]] / total) if cats else 0.0
        return Label(categories=cats, is_complaint=complaint and bool(cats), score=round(score, 3))
