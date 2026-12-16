import numpy as np
import pandas as pd
import pytest

from nlp import merge_labels, sample_for_labeling
from nlp.labels import label_cols, read_labeled


@pytest.fixture
def parts(posts):
    return sample_for_labeling.split(posts, ["a", "b", "c"], gold=60, overlap=12, pool=90)


def ids(df):
    return set(zip(df["group_id"], df["post_id"]))


def test_split_gold_pool_disjoint_and_overlap_shared(parts):
    gold, train = parts
    all_gold = set().union(*(ids(d) for d in gold.values()))
    all_train = set().union(*(ids(d) for d in train.values()))
    assert len(all_gold) == 60 and len(all_train) == 90
    assert not all_gold & all_train
    shared = ids(gold["a"]) & ids(gold["b"]) & ids(gold["c"])
    assert len(shared) == 12
    assert "checked" in train["a"].columns and "checked" not in gold["a"].columns
    assert all(c in gold["a"].columns for c in label_cols())


def fill(df, rng, flip=0.0, base=None):
    """Имитация разметчика: base — «истина», flip — доля случайных ошибок."""
    out = df.copy()
    for c in label_cols():
        truth = base[c].values if base is not None else rng.integers(0, 2, len(out))
        noise = rng.random(len(out)) < flip
        out[c] = np.where(noise, 1 - truth, truth).astype(str)
    return out


def test_read_labeled_rejects_garbage(tmp_path, parts):
    df = parts[0]["a"].copy()
    df.loc[df.index[0], "is_complaint"] = "да"
    p = tmp_path / "gold_a.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError):
        read_labeled(p)


def test_read_labeled_skips_unlabeled_rows(tmp_path, parts):
    df = parts[0]["a"].copy()
    df.loc[df.index[:3], "is_complaint"] = "1"  # размечены только 3 строки
    p = tmp_path / "gold_a.csv"
    df.to_csv(p, index=False)
    assert len(read_labeled(p)) == 3


@pytest.mark.parametrize("flip", [0.0, 0.3])
def test_merge_gold_agreement_and_majority(tmp_path, parts, flip):
    gold, _ = parts
    rng = np.random.default_rng(0)
    truth = {k: v for k, v in zip(ids(pd.concat(gold.values())), rng.integers(0, 2, (200, len(label_cols()))))}
    paths = []
    for name, df in gold.items():
        base = pd.DataFrame([truth[(g, p)] for g, p in zip(df["group_id"], df["post_id"])], columns=label_cols())
        f = fill(df, rng, flip=flip, base=base)
        path = tmp_path / f"gold_{name}.csv"
        f.to_csv(path, index=False)
        paths.append(path)
    labels = merge_labels.load_parts(paths)
    agr = merge_labels.agreement(labels)
    assert len(agr) == len(label_cols())
    if flip == 0:
        assert (agr["kappa_mean"] == 1.0).all()
    else:
        assert agr["kappa_mean"].mean() < 0.9  # ошибки разметчиков снижают согласованность
    merged, ties = merge_labels.majority(labels, drop_ties=True)
    assert merged["n_annotators"].max() == 3
    assert len(merged) + ties == 60 and (ties == 0 if flip == 0 else True)


def test_merge_train_requires_checked(tmp_path, parts):
    _, train = parts
    df = fill(train["a"], np.random.default_rng(1))
    df["checked"] = ["1"] * 10 + [""] * (len(df) - 10)
    p = tmp_path / "train_a.csv"
    df.to_csv(p, index=False)
    assert len(merge_labels.load_parts([p], require_checked=True)) == 10


def test_read_labeled_excel_cp1251_semicolon(tmp_path, parts):
    """Файл, который русский Excel сохранил кнопкой «Сохранить»: Windows-1251 и разделитель «;»."""
    df = parts[0]["a"].head(4).copy()
    df["is_complaint"] = ["1", "0", "1", "0"]
    df["дороги"] = ["1", "", "", ""]
    p = tmp_path / "gold_a.csv"
    df.to_csv(p, index=False, sep=";", encoding="cp1251")
    got = read_labeled(p)
    assert list(got["is_complaint"]) == [1, 0, 1, 0] and got["дороги"].sum() == 1
    assert got["text"].str.len().min() > 0  # кириллица прочиталась


def test_written_csv_has_bom(tmp_path, parts):
    from nlp.labels import CSV_ENCODING
    p = tmp_path / "x.csv"
    parts[0]["a"].to_csv(p, index=False, encoding=CSV_ENCODING)
    assert p.read_bytes().startswith(b"\xef\xbb\xbf")


def test_exclude_groups_and_already_labeled(tmp_path, posts):
    labeled = posts[posts.group_id == 2].head(10)[["group_id", "post_id"]]
    labeled.to_csv(tmp_path / "gold_a.csv", index=False)
    out = sample_for_labeling.exclude(posts, ["pub_a"], [str(tmp_path / "*.csv")])
    assert "pub_a" not in set(out.screen_name)
    assert not set(zip(out.group_id, out.post_id)) & set(zip(labeled.group_id, labeled.post_id))
    assert len(out) == (posts.screen_name != "pub_a").sum() - 10
