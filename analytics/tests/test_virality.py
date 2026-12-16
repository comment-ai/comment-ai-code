from tasks import t5_virality


def test_t5_virality(posts):
    res = t5_virality.run(posts)
    assert res["n_test"] > 0 and 0 < res["positive_share"] < 0.5
    assert "roc_auc" in res
