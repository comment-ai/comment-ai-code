from tasks import t7_weekday_weekend


def test_t7_weekday_weekend(posts):
    results = t7_weekday_weekend.run(posts)
    assert len(results) == 3
    assert all(0 <= r.p_value <= 1 for r in results)
