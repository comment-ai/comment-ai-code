from pathlib import Path

from app.categorize import KeywordCategorizer


CONFIG = Path(__file__).resolve().parents[2] / "config"


POST = {
    "id": 101, "owner_id": -555, "from_id": -555, "signer_id": 42, "date": 1759395600,
    "text": "Опять яма на дороге у дома 5, [id42|Иван] уже писал в администрацию. Сколько можно?",
    "likes": {"count": 7}, "reposts": {"count": 1}, "views": {"count": 900}, "comments": {"count": 3},
    "attachments": [{"type": "photo"}], "marked_as_ads": 0,
    "_group_id": 555, "_screen_name": "test_pub", "_collected_at": "2026-10-02T12:00:00Z",
}


def test_keyword_categorizer():
    cat = KeywordCategorizer.from_file(CONFIG / "categories.json")
    lbl = cat.label(POST["text"])
    assert lbl.categories[0] == "дороги" and lbl.is_complaint
    none = cat.label("Сегодня в Эрмитаже открылась выставка")
    assert none.categories == [] and not none.is_complaint
    assert cat.label("Гололёд на тротуаре").categories == ["дороги"]
