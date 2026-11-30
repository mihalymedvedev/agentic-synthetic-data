import importlib.util
import json
from pathlib import Path

import pytest

from agentic_synth.data import bears as B

REPO = Path(__file__).parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def box(name, xyxy=(0.1, 0.1, 0.5, 0.5), group=False, depiction=False):
    return B.Box(name, xyxy, group, depiction)


def test_a_true_box_is_detected_as_the_prediction_that_overlaps_it_most():
    """The one matching rule behind Experiment B's misses, mix-ups and curves at equal recall."""
    from agentic_synth.detector.bears_eval import MATCH_IOU, detected_as

    true = [0.0, 0.0, 0.5, 0.5]
    near, half, less = [0.0, 0.0, 0.5, 0.48], [0.0, 0.0, 0.5, 0.25], [0.0, 0.0, 0.5, 0.24]
    assert detected_as(true, []) is None  # nothing detected: a miss
    assert detected_as(true, [(0, [0.6, 0.6, 0.9, 0.9])]) is None  # a box elsewhere
    assert MATCH_IOU == 0.5 and detected_as(true, [(1, half)]) == 1  # IoU 0.5 is enough
    assert detected_as(true, [(1, less)]) is None  # IoU 0.48 is not
    assert detected_as(true, [(1, half), (0, near), (1, less)]) == 0  # the most overlap wins
    assert detected_as(true, [(1, near), (0, near)]) == 1  # the same overlap: the first
    # not one-to-one: a wide box finds both of the boxes it covers half of
    wide, right = [0.0, 0.0, 1.0, 0.5], [0.5, 0.0, 1.0, 0.5]
    assert detected_as(true, [(0, wide)]) == 0 and detected_as(right, [(0, wide)]) == 0


def test_confusion_counts_what_each_true_box_is_detected_as(tmp_path, monkeypatch):
    """bears_eval.confusion with a detector that is a table of boxes: no model."""
    import sys
    import types

    from agentic_synth.detector import bears_eval

    bear, panda = [0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]
    labels = {"a": "0 0.25 0.25 0.5 0.5\n1 0.75 0.75 0.5 0.5\n", "b": "1 0.5 0.5 1 1\n"}
    labels |= {"c": "", "d": ""}
    # a: the bear, and the panda as a bear; b: its panda missed; c: a false alarm; d: no box
    found = {"a": [(0, bear), (0, panda)], "b": [], "c": [(1, [0.1, 0.1, 0.3, 0.3])], "d": []}
    for sub in ("images", "labels", "yolo_bears"):
        (tmp_path / sub).mkdir()
    for stem, text in labels.items():
        (tmp_path / "labels" / f"{stem}.txt").write_text(text)
    photos = "".join(f"{tmp_path / 'images' / stem}.jpg\n" for stem in labels)
    (tmp_path / "yolo_bears" / "dev.txt").write_text(photos)

    def column(values):
        return types.SimpleNamespace(tolist=lambda: values)

    class Yolo:
        def __init__(self, weights):
            pass

        def predict(self, batch, **kw):
            dets = [found[Path(p).stem] for p in batch]
            boxes = [(column([c for c, _ in d]), column([b for _, b in d])) for d in dets]
            return [
                types.SimpleNamespace(boxes=types.SimpleNamespace(cls=c, xyxyn=b)) for c, b in boxes
            ]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=Yolo))
    monkeypatch.setattr(bears_eval, "BEARS_DIR", tmp_path / "yolo_bears")
    c = bears_eval.confusion(Path("w.pt"), "dev")
    assert (c["bear_as_bear"], c["bear_as_panda"], c["bear_as_missed"]) == (1, 0, 0)
    assert (c["panda_as_bear"], c["panda_as_panda"], c["panda_as_missed"]) == (1, 0, 1)
    assert (c["neg_images"], c["neg_images_with_detection"]) == (2, 1) and len(c) == 8
    assert bears_eval.rates(c) == {"fa": 50.0, "missed": 100 / 3, "p2b": 50.0}
    # the base detector has COCO's classes: only its "bear" counts, as bear
    found["a"] = [(bears_eval.COCO_BEAR, bear), (0, panda)]
    base = bears_eval.confusion(Path("base.pt"), "dev", base=True)
    assert (base["bear_as_bear"], base["panda_as_missed"]) == (1, 2)
    assert base["neg_images_with_detection"] == 0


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


def test_d_test_has_each_look_alike_kind_and_a_training_set_has_the_pools_mix(monkeypatch):
    """The two ways a set gets its images without a bear or panda. D_test and D_dev take them
    from the seven kinds in turn: as many of a rare kind as of a common one. A training set's
    are a sample of the pool that is left, so mostly its common kind. The module's docstring
    once said of all of them that they were spread over the kinds."""
    sizes = {"TEST_PER_CLASS": 2, "DEV_PER_CLASS": 2, "NEG_TEST": 14, "NEG_DEV": 7}
    for attr, n in (sizes | {"NEG_TRAIN": 50, "SHOTS": (2,), "SEEDS": (0,)}).items():
        monkeypatch.setattr(B, attr, n)
    out = {f"{c}{k}": B.Image(f"{c}{k}", "train", [box(name)])
           for c, name in (("B", "Brown bear"), ("P", "Panda")) for k in range(8)}  # fmt: skip
    for j, name in enumerate(B.NEGATIVES):  # a pool as Open Images has it: mostly dogs
        for k in range(400 if name == "Dog" else 12):
            out[f"n{j}_{k}"] = B.Image(f"n{j}_{k}", "train", [box(name)])
    pools = B.build_pools(out)
    sets = B.make_sets(pools)
    sets |= B.real_sets(sets)
    assert B.by_kind(sets["test"], pools.labels) == dict.fromkeys(B.NEGATIVES, 2)
    assert B.by_kind(sets["dev"], pools.labels) == dict.fromkeys(B.NEGATIVES, 1)
    pool = B.by_kind(sets["pool_neg"], pools.labels)
    assert pool == dict.fromkeys(B.NEGATIVES, 9) | {"Dog": 397}  # what D_test and D_dev left
    train = B.by_kind(sets["neg_s0"], pools.labels)
    assert sum(train.values()) == 50 and train["Dog"] >= 35  # 88% of the pool is dogs
    assert B.by_kind(sets["real_n2_s0"], pools.labels) == {}  # every image has its box


def test_an_image_without_a_bear_or_panda_is_counted_by_what_it_shows():
    both = B.Image("a", "train", [box("Dog"), box("Red panda")])
    assert B.kind_of(both) == "Red panda"  # the first of NEGATIVES, as build_pools files it
    bear = B.Image("b", "train", [box("Brown bear")])
    assert B.kind_of(bear) == "other"  # no look-alike: a bear whose box the label fixes drop
    labels = {"a": [], "b": [], "c": [(0, (0.1, 0.1, 0.5, 0.5))]}
    images = [bear, both, B.Image("c", "train", [box("Brown bear"), box("Cat")])]
    assert B.by_kind(images, labels) == {"Red panda": 1, "other": 1}  # c has a bear: not counted
    assert list(B.by_kind([bear, both], labels)) == ["Red panda", "other"]  # NEGATIVES' order


def test_apply_fixes():
    a, b = B.Image("a", "test", []), B.Image("b", "test", [])
    labels = {"a": [(0, (0, 0, 1, 1)), (0, (0, 0, 0.5, 0.5))], "b": [(1, (0, 0, 1, 1))]}
    sets = {"test": [a, b], "pool_bear": [a]}
    fixes = {"relabel": [["a", 0, "panda"]], "drop_box": [["a", 1]], "drop_image": ["b"]}
    assert B.apply_fixes(sets, labels, fixes) == {"relabel": 1, "drop_box": 1, "drop_image": 1}
    assert labels["a"] == [(1, (0, 0, 1, 1))]
    assert [i.image_id for i in sets["test"]] == ["a"] and sets["pool_bear"] == [a]


HEADER = (
    "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,"
    "IsGroupOf,IsDepiction,IsInside"
)


@pytest.fixture
def oi(tmp_path, monkeypatch):
    """A small Open Images in tmp_path: annotation files for three splits, and a download that
    fails for the image ids in the returned set."""
    mid = {name: m for m, name in B.MIDS.items()}
    rows = {"train": [], "validation": [], "test": []}
    for k in range(60):
        for name, official in (("Brown bear", "test"), ("Panda", "validation")):
            split = official if k < 14 else "train"
            rows[split].append(f"{name[0].lower()}{k:02d},xclick,{mid[name]},1,0.1,0.6,0.2,0.7")
        for j, name in enumerate(B.NEGATIVES):
            split = ("test", "validation", "train")[min(k // 2, 2)]
            rows[split].append(f"n{j}{k:02d},xclick,{mid[name]},1,0.1,0.6,0.2,0.7")
        rows["train"].append(f"x{k:02d},xclick,/m/0mkg,1,0,1,0,1")  # an accordion: not read
    dirs = {k: tmp_path / k for k in ("csv", "images", "labels", "yolo_bears")}
    dirs["csv"].mkdir()
    for split, name in B.CSV_FOR.items():
        lines = [HEADER, *(r + ",0,0,0,0,0" for r in rows[split])]
        (dirs["csv"] / name).write_text("\n".join(lines) + "\n")
    dead: set[str] = set()
    for attr, d in (("CSV_DIR", "csv"), ("IMAGES_DIR", "images"), ("LABELS_DIR", "labels"),
                    ("BEARS_DIR", "yolo_bears")):  # fmt: skip
        monkeypatch.setattr(B, attr, dirs[d])
    monkeypatch.setattr(B, "IDS_DIR", dirs["yolo_bears"] / "ids")
    monkeypatch.setattr(B, "FIXES", dirs["yolo_bears"] / "label_fixes.json")
    sizes = {
        "TEST_PER_CLASS": 8,
        "DEV_PER_CLASS": 4,
        "NEG_TEST": 14,
        "NEG_DEV": 7,
        "NEG_TRAIN": 10,
        "SHOTS": (2, 4),
        "SEEDS": (0, 1),
    }
    for attr, n in sizes.items():
        monkeypatch.setattr(B, attr, n)
    monkeypatch.setattr(B, "download", lambda im: "failed" if im.image_id in dead else "ok")
    return dead


def built(name):
    """A built set: the image ids of its list, in order."""
    return [Path(x).stem for x in (B.BEARS_DIR / f"{name}.txt").read_text().split()]


def test_a_dead_image_leaves_its_published_set_and_nothing_else(oi, capsys):
    """The build of the published sets (ids/). Without them a download that fails redraws the
    sets, and the redraw shuffles pools that have lost an image: D_test comes out as another
    set."""
    B.BEARS_DIR.mkdir()
    B.main([])  # nothing published yet: the sets are drawn, and published
    assert "no published lists" in capsys.readouterr().out
    assert len(built("test")) == 30 and (B.IDS_DIR / "test.txt").exists()
    toy, other = built("test")[0], built("dev")[0]  # a label check finds two wrong labels
    B.FIXES.write_text(json.dumps({"drop_image": [toy], "drop_box": [[other, 0]]}))
    B.main(["--draw"])
    names = ["test", "dev", "ft_real_n2_s0", "ft_real_n4_s0", "neg_s0", "ft_real_n4_s1", "neg_s1"]
    first = {k: built(k) for k in names}
    ids = {f.name: f.read_text() for f in sorted(B.IDS_DIR.iterdir())}
    assert list(ids) == [f"{k}.txt" for k in sorted(B.set_names())]
    assert ids["test.txt"].split()[:2] == [f"test/{first['test'][0]}", f"test/{first['test'][1]}"]
    assert len(first["test"]) == 29 and toy not in first["test"]  # the published set: fixed
    assert other in first["dev"] and (B.LABELS_DIR / f"{other}.txt").read_text() == ""
    manifest = (B.BEARS_DIR / "manifest.json").read_text()
    assert json.loads(manifest)["label_fixes"] == {"relabel": 0, "drop_box": 1, "drop_image": 1}
    # the images without a bear or panda by kind: every set's, and the pool the training
    # sets' are sampled from. D_dev's image that lost its only box shows none of the seven
    kinds = json.loads(manifest)["negatives_by_kind"]
    assert kinds["test"] == dict.fromkeys(B.NEGATIVES, 2)
    assert kinds["dev"] == dict.fromkeys(B.NEGATIVES, 1) | {"other": 1}
    assert sorted(kinds) == ["dev", "neg_s0", "neg_s1", "test"]
    counts = json.loads(manifest)["sets"]
    assert all(sum(v.values()) == counts[k]["negative_images"] for k, v in kinds.items())
    pool = json.loads(manifest)["pool_neg_by_kind"]
    assert sum(pool.values()) == json.loads(manifest)["pool_sizes"]["pool_neg"]

    B.main([])  # from the published sets: the same build, to the byte
    assert {k: built(k) for k in names} == first
    assert (B.BEARS_DIR / "manifest.json").read_text() == manifest
    assert "other images than the published" not in capsys.readouterr().out

    # The lists are what is built, not the draw: a list that a draw from these annotation files
    # does not give. Its first image is one the draw left out, the others are in another order.
    spare = sorted({f"b{k:02d}" for k in range(14)} - set(first["test"]))[0]
    lines = ids["test.txt"].split()
    (B.IDS_DIR / "test.txt").write_text("\n".join([f"test/{spare}", *reversed(lines[1:])]) + "\n")
    B.main([])
    assert built("test") == [spare, *reversed(first["test"][1:])]
    assert all(built(k) == first[k] for k in names[1:])  # the other sets: as published
    said = capsys.readouterr().out
    assert "1 of 8 sets come out with other images than the published ones (test)" in said
    (B.IDS_DIR / "test.txt").write_text(ids["test.txt"])

    (B.IDS_DIR / "neg_s1.txt").unlink()  # one list lost: no silent draw of all the sets
    with pytest.raises(SystemExit, match=r"1 of the 8 published lists are missing .*neg_s1"):
        B.main([])
    assert {f.name: f.read_text() for f in sorted(B.IDS_DIR.iterdir())} == {
        k: v for k, v in ids.items() if k != "neg_s1.txt"
    }
    (B.IDS_DIR / "neg_s1.txt").write_text(ids["neg_s1.txt"])

    lost = first["test"][2]
    oi.add(lost)
    B.main([])  # one of D_test's images is gone from the server
    assert built("test") == [x for x in first["test"] if x != lost]
    assert all(built(k) == first[k] for k in names[1:])
    after = json.loads((B.BEARS_DIR / "manifest.json").read_text())
    assert after["missing"] == {"test": [lost]} and after["unusable"]["failed"] == 1
    assert (
        after["sets"]["test"]["images"] == 28
        and after["sets"]["dev"] == (json.loads(manifest)["sets"]["dev"])
    )
    assert {f.name: f.read_text() for f in sorted(B.IDS_DIR.iterdir())} == ids  # still published

    B.main(["--draw"])  # drawn anew without it: the size holds, the set does not
    redrawn = built("test")
    assert len(redrawn) == 29 and lost not in redrawn
    assert len(set(redrawn) - set(first["test"])) > 1  # more than the one replacement
    assert (B.IDS_DIR / "test.txt").read_text() != ids["test.txt"]  # --draw publishes its draw


def test_an_image_the_fixes_drop_later_leaves_its_published_set(oi, capsys):
    """label_fixes.json gets a new drop_image after the lists were written. Once the build took
    the published list, with the image in it, and its manifest still counted the fix."""
    B.BEARS_DIR.mkdir()
    B.main([])
    first, ids = built("test"), (B.IDS_DIR / "test.txt").read_text()
    toy = first[3]
    B.FIXES.write_text(json.dumps({"drop_image": [toy]}))
    capsys.readouterr()
    B.main([])
    assert built("test") == [x for x in first if x != toy]
    manifest = json.loads((B.BEARS_DIR / "manifest.json").read_text())
    assert manifest["label_fixes"]["drop_image"] == 1
    assert manifest["sets"]["test"]["images"] == len(first) - 1
    assert manifest["dropped_since_published"] == {"test": [toy]}
    assert "label_fixes.json drops images that the published lists still have" in (
        capsys.readouterr().out
    )
    assert (B.IDS_DIR / "test.txt").read_text() == ids  # the list is the experiments' record
    B.main(["--draw"])  # a draw publishes the sets as they are now: nothing dropped "since"
    assert toy not in (B.IDS_DIR / "test.txt").read_text()
    B.main([])
    assert "dropped_since_published" not in (B.BEARS_DIR / "manifest.json").read_text()


def test_a_published_image_must_be_in_the_annotation_files(oi):
    assert B.pinned("test", B.build_pools({}), {}) is None  # not published: the caller draws
    B.write_ids("test", [B.Image("b01", "test"), B.Image("p20", "train")])
    assert (B.IDS_DIR / "test.txt").read_text() == "test/b01\ntrain/p20\n"
    images = B.read_csv(B.CSV_DIR / B.CSV_FOR["test"], "test")
    with pytest.raises(SystemExit, match="1 of its images are not in the annotation files"):
        B.pinned("test", B.build_pools(images), images)  # the train file is missing
    images |= B.read_csv(B.CSV_DIR / B.CSV_FOR["train"], "train")
    pools = B.build_pools(images)
    assert [i.image_id for i in B.pinned("test", pools, images)] == ["b01", "p20"]
    B.write_ids("test", [B.Image("b01", "train")])  # known, but under another split
    with pytest.raises(SystemExit, match="the first: train/b01"):
        B.pinned("test", pools, images)
    B.write_ids("test", [B.Image("b01", "test")])
    images["b01"].boxes[0] = box("Brown bear", group=True)  # these annotations call it a group
    with pytest.raises(SystemExit, match="or have no usable box there .the first: test/b01"):
        B.pinned("test", B.build_pools(images), images)


def test_d_val_is_built_from_its_published_list(oi, monkeypatch):
    val = script("build_val")
    monkeypatch.setattr(val, "PER_CLASS", 3)
    monkeypatch.setattr(val, "NEG", 7)
    B.BEARS_DIR.mkdir()
    B.main([])
    val.main([])  # not published yet: drawn from the images no other set uses, and published
    first, manifest = built("val"), (B.BEARS_DIR / "val_manifest.json").read_text()
    used = {x for k in ("test", "dev", "ft_real_n4_s0", "ft_real_n4_s1") for x in built(k)}
    assert len(first) == 13 and not used & set(first)
    assert (B.IDS_DIR / "val.txt").read_text() == "".join(f"train/{x}\n" for x in first)
    assert json.loads(manifest)["negatives_by_kind"] == dict.fromkeys(B.NEGATIVES, 1)
    val.main([])
    assert built("val") == first and (B.BEARS_DIR / "val_manifest.json").read_text() == manifest
    # the list is what is built, not a draw: the same images in another order
    (B.IDS_DIR / "val.txt").write_text("".join(f"train/{x}\n" for x in reversed(first)))
    val.main([])
    assert built("val") == first[::-1]
    (B.IDS_DIR / "val.txt").write_text("".join(f"train/{x}\n" for x in first))
    oi.add(first[0])
    val.main([])  # a dead image leaves the set; the others stay, in their order
    assert built("val") == first[1:]
    after = json.loads((B.BEARS_DIR / "val_manifest.json").read_text())
    assert after["missing"] == [first[0]] and after["counts"]["images"] == 12


def test_d_val_shares_no_image_with_the_published_sets(oi, monkeypatch):
    """D_val is drawn from what the published sets leave, not from what a new draw of them
    would leave. Once it was the draw: with a published set that the draw no longer gives, D_val
    could take one of that set's images."""
    val = script("build_val")
    monkeypatch.setattr(val, "PER_CLASS", 3)
    monkeypatch.setattr(val, "NEG", 7)
    B.BEARS_DIR.mkdir()
    with pytest.raises(SystemExit, match="8 of their lists are missing"):
        val.main([])  # no other set is published yet: nothing to keep clear of
    B.main([])
    val.main([])
    first, dev = built("val"), (B.IDS_DIR / "dev.txt").read_text()
    bear = first[0]  # a train image no drawn set uses: the published D_dev now has it
    (B.IDS_DIR / "dev.txt").write_text(dev + f"train/{bear}\n")
    assert val.taken() >= {bear, *built("test")}
    with pytest.raises(
        SystemExit, match=f"1 of D_val's images are in another published set too .*{bear}"
    ):
        val.main([])  # the published D_val and the published D_dev share it
    assert built("val") == first  # nothing was built
    val.main(["--draw"])  # drawn anew from what the published sets leave
    again = built("val")
    assert len(again) == 13 and bear not in again and again != first
    assert (B.IDS_DIR / "val.txt").read_text() == "".join(f"train/{x}\n" for x in again)
    B.FIXES.write_text(json.dumps({"drop_image": [again[0]]}))  # dropped as a toy: not free
    val.main(["--draw"])
    assert again[0] not in built("val") and bear not in built("val")


def test_the_published_sets_are_the_ones_in_the_docs():
    """data/yolo_bears/ids: the sets of the manifests, which no two share an image of, as the
    README says."""
    ids = {f.stem: f.read_text().split() for f in (REPO / "data" / "yolo_bears" / "ids").iterdir()}
    assert sorted(ids) == sorted([*B.set_names(), "val"])
    lines = [x for v in ids.values() for x in v]
    assert all(x.split("/")[0] in B.CSV_FOR and len(x.split("/")[1]) == 16 for x in lines)
    manifest = json.loads((REPO / "data" / "yolo_bears" / "manifest.json").read_text())
    val = json.loads((REPO / "data" / "yolo_bears" / "val_manifest.json").read_text())
    sizes = {k: v["images"] for k, v in manifest["sets"].items()}
    assert {k: len(v) for k, v in ids.items()} == sizes | {"val": val["counts"]["images"]}
    assert (len(ids["test"]), len(ids["dev"]), len(ids["val"])) == (581, 194, 380)
    train = {s: set(ids[f"real_n50_s{s}"]) | set(ids[f"neg_s{s}"]) for s in B.SEEDS}
    assert [len(train[s]) for s in B.SEEDS] == [292, 296, 296]
    assert all(set(ids[f"real_n10_s{s}"]) <= set(ids[f"real_n50_s{s}"]) for s in B.SEEDS)
    apart = [set(ids["test"]), set(ids["dev"]), set(ids["val"]), set().union(*train.values())]
    assert sum(map(len, apart)) == len(set().union(*apart))
    shared = [len(train[a] & train[b]) for a, b in ((0, 1), (0, 2), (1, 2))]
    assert min(shared) == 12 and max(shared) == 14  # the data seeds are not independent draws
    counts = {s: sum(x.startswith(s + "/") for x in ids["test"]) for s in B.CSV_FOR}
    assert counts == manifest["oi_split_of_test"]
    # The look-alike kinds, as the README and docs/experiment_b.md give them: the pool that
    # the training sets' photos are sampled from is mostly dogs and cats, and D_test has about
    # as many photos of each kind.
    pool, kinds = manifest["pool_neg_by_kind"], manifest["negatives_by_kind"]
    assert sum(pool.values()) == manifest["pool_sizes"]["pool_neg"] == 37320
    assert pool == {"Teddy bear": 978, "Red panda": 308, "Raccoon": 306, "Skunk": 11,
                    "Cattle": 2915, "Dog": 20529, "Cat": 12273}  # fmt: skip
    assert kinds["test"] == {"Teddy bear": 43, "Red panda": 65, "Raccoon": 46, "Skunk": 44,
                             "Cattle": 43, "Dog": 43, "Cat": 42, "other": 13}  # fmt: skip
    assert all(sum(v.values()) == manifest["sets"][k]["negative_images"] for k, v in kinds.items())
    rare = ("Red panda", "Raccoon", "Skunk")
    train = [kinds[f"neg_s{s}"] for s in B.SEEDS]
    assert [[t.get(k, 0) for k in rare] for t in train] == [[1, 2, 1], [2, 2, 0], [3, 0, 0]]
    assert [t["Dog"] + t["Cat"] for t in train] == [177, 175, 168]  # of 200


def test_the_train_subset_is_the_header_and_the_classes_rows():
    oi_subset = script("oi_subset")
    rows = [b"ImageID,Source,LabelName,Confidence\n", b"a,xclick,/m/03bj1,1\n",
            b"b,xclick,/m/0mkg,1\n", b"c,activemil,/m/06l9r,1\n", b"/m/03bj1,xclick,/m/01,1\n",
            b"\n", b"e,xclick", b"d,xclick,/m/01dws,1"]  # fmt: skip
    # a blank line and a row cut short are no rows: once the blank one ended the run (IndexError)
    assert list(oi_subset.subset(rows)) == [rows[0], rows[1], rows[3], rows[7]]
    assert len(oi_subset.SHA256) == 64 and len(B.MIDS) == 11
