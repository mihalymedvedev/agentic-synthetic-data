import pytest

from agentic_synth.data.splits import Index, make_splits, yolo_lines

CATS = [
    {"id": 1, "name": "person"},
    {"id": 11, "name": "fire hydrant"},
    {"id": 13, "name": "stop sign"},
    {"id": 14, "name": "parking meter"},
]


def fake_index(n_neg=120, n_per_target=40) -> Index:
    images, anns, next_id = [], [], 1
    for _ in range(n_neg):
        images.append({"id": next_id, "file_name": f"{next_id}.jpg", "width": 100, "height": 100})
        anns.append({"image_id": next_id, "category_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 0})
        next_id += 1
    for cat in (11, 13, 14):
        for _ in range(n_per_target):
            images.append(
                {"id": next_id, "file_name": f"{next_id}.jpg", "width": 100, "height": 100}
            )
            anns.append(
                {"image_id": next_id, "category_id": cat, "bbox": [5, 5, 20, 20], "iscrowd": 0}
            )
            next_id += 1
    # one image with two targets, one with a crowd-only target
    images.append({"id": next_id, "file_name": "both.jpg", "width": 100, "height": 100})
    anns += [
        {"image_id": next_id, "category_id": 11, "bbox": [0, 0, 5, 5], "iscrowd": 0},
        {"image_id": next_id, "category_id": 13, "bbox": [50, 50, 5, 5], "iscrowd": 0},
    ]
    images.append({"id": next_id + 1, "file_name": "crowd.jpg", "width": 100, "height": 100})
    anns.append({"image_id": next_id + 1, "category_id": 14, "bbox": [0, 0, 5, 5], "iscrowd": 1})
    return Index.from_coco({"categories": CATS, "images": images, "annotations": anns})


def test_contiguous_ids_follow_coco_order():
    idx = fake_index()
    assert idx.names == ["person", "fire hydrant", "stop sign", "parking meter"]
    assert idx.cat_to_cls == {1: 0, 11: 1, 13: 2, 14: 3}


def test_yolo_lines_normalise_and_drop_crowd():
    anns = [
        {"category_id": 11, "bbox": [10, 20, 40, 20], "iscrowd": 0},
        {"category_id": 11, "bbox": [0, 0, 5, 5], "iscrowd": 1},
        {"category_id": 11, "bbox": [0, 0, 0, 5], "iscrowd": 0},
    ]
    assert yolo_lines(anns, 200, 100, {11: 10}) == ["10 0.150000 0.300000 0.200000 0.200000"]


def test_splits_are_disjoint_nested_and_clean():
    idx = fake_index()
    s = make_splits(
        idx,
        base_size=60,
        shots=(5, 10),
        seeds=(0, 1),
        dev_pos=8,
        dev_neg=10,
        base_val_size=20,
        replay_factor=2,
    )
    base = set(s.base_train) | set(s.base_val)
    targets = {"fire hydrant", "stop sign", "parking meter"}
    # base sets never contain a target, crowd boxes included
    assert all(not (idx.classes_in(i) & targets) for i in base)
    assert set(s.base_train).isdisjoint(s.base_val)
    assert set(s.dev).isdisjoint(base)
    for (n, seed), ids in s.real.items():
        assert set(ids).isdisjoint(s.dev) and set(ids).isdisjoint(base)
        for t in targets:  # at least n images per class (an image can count for two classes)
            assert sum(t in idx.classes_in(i) for i in ids) >= n
        assert set(s.replay[(n, seed)]) <= set(s.base_train)
        assert len(s.replay[(n, seed)]) == 2 * len(ids)
    assert set(s.real[(5, 0)]) <= set(s.real[(10, 0)])  # nested
    assert s.real[(10, 0)] != s.real[(10, 1)]  # seeds differ
    assert len(s.base_train) == 60 and len(s.base_val) == 20


def test_splits_deterministic():
    a = make_splits(fake_index(), base_size=50, shots=(5,), seeds=(0,), dev_pos=8, dev_neg=10)
    b = make_splits(fake_index(), base_size=50, shots=(5,), seeds=(0,), dev_pos=8, dev_neg=10)
    assert a.real == b.real and a.dev == b.dev and a.base_train == b.base_train


def test_dev_has_positives_for_every_target():
    idx = fake_index()
    s = make_splits(idx, base_size=50, shots=(5,), seeds=(0,), dev_pos=8, dev_neg=10)
    for t in ("fire hydrant", "stop sign", "parking meter"):
        assert sum(t in idx.classes_in(i) for i in s.dev) >= 8
    assert (
        len(
            [
                i
                for i in s.dev
                if not idx.classes_in(i) & {"fire hydrant", "stop sign", "parking meter"}
            ]
        )
        == 10
    )


@pytest.mark.parametrize("n", [5, 10])
def test_real_size_bounded(n):
    s = make_splits(fake_index(), base_size=50, shots=(n,), seeds=(0,), dev_pos=8, dev_neg=10)
    assert len(s.real[(n, 0)]) <= 3 * n
