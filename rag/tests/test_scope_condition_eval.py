from rag.evaluation.ace import scope_condition_eval as sce


def test_grouping_covers_exactly_the_given_ids():
    ids = list(sce.PROVISIONAL_GROUP)
    assert len(ids) == 20
    assert sce.check_grouping(ids) == []
    assert sum(g == "A" for g in sce.PROVISIONAL_GROUP.values()) == 10
    kinds = list(sce.CHANGE_KIND.values())
    assert (kinds.count("replace"), kinds.count("add"), kinds.count("remove")) == (12, 7, 1)


def test_grouping_reports_missing_and_extra_ids():
    ids = list(sce.PROVISIONAL_GROUP)[:-1] + ["gt-unknown"]
    problems = sce.check_grouping(ids)
    assert any("missing" in p and "gt-unknown" in p for p in problems)


def test_rejection_table_seed0_and_mean():
    rows = [{"cf_id": "a"}, {"cf_id": "b"}]
    per_seed = [{"a": False, "b": True}, {"a": False, "b": False}]
    t = sce.rejection_table(rows, per_seed)
    assert t["seed0"] == {"value": 0.5, "numerator": 1, "denominator": 2}
    assert t["mean_over_seeds"] == 0.75
    assert sce.rejection_table([], per_seed)["mean_over_seeds"] is None
