from nlp.labels import label_cols


def test_synthetic_set_is_valid():
    from nlp.synthetic.build import build
    df = build()
    assert len(df) > 200 and (df.group_id == 0).all() and df.post_id.is_unique
    assert df.is_complaint.sum() > 100
    assert all(df.loc[df.is_complaint == 1, c].sum() >= 15 for c in label_cols()[1:])
