from tasks import t1_dynamics


def test_t1_dynamics(posts):
    tables = t1_dynamics.run(posts)
    assert tables["by_hour"].shape[1] <= 24
    assert set(tables["by_weekday"].columns) <= set(t1_dynamics.WEEKDAYS)
    assert tables["by_hour"].values.sum() > 0
