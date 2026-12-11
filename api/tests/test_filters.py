import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.filters import Filters  # noqa: E402


def test_values_go_to_params_not_sql():
    evil = "x') OR 1=1 --"
    where, params = Filters(date_from=date(2026, 1, 1), districts=[evil], categories=["ЖКХ"]).where()
    assert evil not in where
    assert params["districts"] == [evil]
    assert "{districts:Array(String)}" in where and "{date_from:Date}" in where
    assert params["model"] == "keywords"


def test_without_labels():
    where, params = Filters().where(with_labels=False)
    assert where == "1" and params == {}
