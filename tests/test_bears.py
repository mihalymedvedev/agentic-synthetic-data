from agentic_synth.data import bears as B


def box(name, xyxy=(0.1, 0.1, 0.5, 0.5), group=False, depiction=False):
    return B.Box(name, xyxy, group, depiction)


def test_resolve_drops_bear_duplicates_of_children():
    boxes = [box("Bear"), box("Panda", (0.11, 0.1, 0.5, 0.52)), box("Bear", (0.6, 0.6, 0.9, 0.9))]
    labels, dropped = B.resolve(boxes)
    assert dropped == 1
    assert sorted(c for c, _ in labels) == [0, 1]  # the far Bear box stays, as bear


def test_resolve_bear_over_teddy_is_dropped_and_teddy_not_labelled():
    labels, dropped = B.resolve(
        [box("Bear"), box("Teddy bear"), box("Polar bear", (0.6, 0, 1, 0.4))]
    )
    assert dropped == 1 and labels == [(0, (0.6, 0, 1, 0.4))]


def test_resolve_rejects_group_or_depiction():
    assert B.resolve([box("Panda", depiction=True)])[0] is None
    assert B.resolve([box("Brown bear", group=True)])[0] is None


def images():
    out = {}
    for k in range(40):
        for name, split in (("Panda", "train"), ("Brown bear", "test")):
            i = f"{name[0]}{k}"
            out[i] = B.Image(i, split if k % 2 else "train", [box(name)])
        out[f"n{k}"] = B.Image(f"n{k}", "train", [box(B.NEGATIVES[k % len(B.NEGATIVES)])])
    return out


def test_sets_are_disjoint_and_prefer_the_official_split(monkeypatch):
    monkeypatch.setattr(B, "TEST_PER_CLASS", 10)
    monkeypatch.setattr(B, "DEV_PER_CLASS", 5)
    monkeypatch.setattr(B, "NEG_TEST", 7)
    monkeypatch.setattr(B, "NEG_DEV", 7)
    sets = B.make_sets(B.build_pools(images()))
    ids = [{i.image_id for i in sets[k]} for k in ("test", "dev", "pool_bear", "pool_panda")]
    assert sum(map(len, ids)) == len(set().union(*ids))
    bears_in_test = [i for i in sets["test"] if i.image_id.startswith("B")]
    assert all(i.split == "test" for i in bears_in_test)  # 20 official test bears, 10 taken
    negs = [i for i in sets["test"] if i.image_id.startswith("n")]
    assert len({i.boxes[0].name for i in negs}) == 7  # one of each look-alike


def test_apply_fixes():
    a, b = B.Image("a", "test", []), B.Image("b", "test", [])
    labels = {"a": [(0, (0, 0, 1, 1)), (0, (0, 0, 0.5, 0.5))], "b": [(1, (0, 0, 1, 1))]}
    sets = {"test": [a, b], "pool_bear": [a]}
    fixes = {"relabel": [["a", 0, "panda"]], "drop_box": [["a", 1]], "drop_image": ["b"]}
    assert B.apply_fixes(sets, labels, fixes) == {"relabel": 1, "drop_box": 1, "drop_image": 1}
    assert labels["a"] == [(1, (0, 0, 1, 1))]
    assert [i.image_id for i in sets["test"]] == ["a"] and sets["pool_bear"] == [a]
