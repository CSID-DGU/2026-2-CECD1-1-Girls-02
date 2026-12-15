"""Synthetic checks for Phase 4 group folds and the fixed nested-selection rule (no GT, no KB text)."""

from rag.evaluation.ace import group_cv as gc


def _items(n):
    out = []
    for k in range(n):
        rel = ["faq:1"] if k % 3 else []
        out.append({"id": f"q{k}", "relevant": rel, "hits": [{"document_id": "faq:1" if k % 2 else "faq:2"}] * 5})
    return out


def test_group_folds_keep_groups_together_and_are_deterministic():
    items = _items(40)
    gmap = {i["id"]: f"g{int(i['id'][1:]) // 4}" for i in items}
    folds = gc.make_group_folds(gmap)
    a, b = folds(items, 5, 3), folds(items, 5, 3)
    assert a == b and set(a) == {i["id"] for i in items}
    by_group = {}
    for q, f in a.items():
        by_group.setdefault(gmap[q], set()).add(f)
    assert all(len(v) == 1 for v in by_group.values())
    assert gc.split_check(items, gmap, a)["groups_split_across_folds"] == 0


def test_choose_prefers_feasible_then_adoption_then_simplicity():
    m = lambda a, far, call=0.2: {"adoption": a, "far": far, "call_rate": call}  # noqa: E731
    assert gc.choose({"P1": m(0.90, 0.20), "P3@0.2": m(0.83, 0.09), "P4@0.2": m(0.84, 0.10)}) == "P4@0.2"
    assert gc.choose({"P1": m(0.85, 0.08), "P3@0.2": m(0.85, 0.08), "P4@0.2": m(0.80, 0.05)}) == "P1"
    assert gc.choose({"P1": m(0.90, 0.20), "P3@0.2": m(0.83, 0.12), "P4@0.2": m(0.84, 0.15)}) == "P3@0.2"
    # no feasible candidate: lowest FAR wins (the fallback does not re-apply the call-rate bound)
    assert gc.choose({"P1": m(0.90, 0.05, 0.5), "P3@0.2": m(0.83, 0.12), "P4@0.2": m(0.84, 0.11)}) == "P1"
