from tasks import t1_dynamics, t2_districts


def test_t1_dynamics(posts):
    tables = t1_dynamics.run(posts)
    assert tables["by_hour"].shape[1] <= 24
    assert set(tables["by_weekday"].columns) <= set(t1_dynamics.WEEKDAYS)
    assert tables["by_hour"].values.sum() > 0


def test_t2_districts(posts):
    res = t2_districts.run(posts)
    assert {"Приморский", "Невский", "(общегородские)"} <= set(res["profile"].index)
    assert 0 <= res["p_value"] <= 1
