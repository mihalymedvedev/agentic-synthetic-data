import pytest

from agentic_synth import boxes
from agentic_synth.data.coco import Instance, single_instances


def test_iou_cases():
    assert boxes.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert boxes.iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert boxes.iou([0, 0, 10, 10], [5, 5, 15, 15]) == pytest.approx(25 / 175)
    assert boxes.iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0


def test_nms_keeps_the_best_of_the_boxes_that_overlap():
    a, b, far = [0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]  # a and b: IoU 81 / 119
    hits = [(0.9, 0, a), (0.8, 0, b), (0.7, 1, b), (0.6, 0, far)]
    kept = [(0.9, 0, a), (0.7, 1, b), (0.6, 0, far)]  # b stays for class 1: per class
    assert boxes.nms(hits) == kept and boxes.nms(hits[::-1]) == kept  # best first, any order in
    inner = [2, 2, 6, 6]  # inside a: IoU 0.16, and all of it in a
    assert boxes.nms([(0.9, 0, a), (0.5, 0, inner)]) == [(0.9, 0, a), (0.5, 0, inner)]
    assert boxes.nms([(0.9, 0, a), (0.5, 0, inner)], contain_max=0.9) == [(0.9, 0, a)]
    # one label's hits, as OWLv2 gives them for one query: the same rule without the class
    one = boxes.nms_one([(0.9, a), (0.8, b), (0.6, far)])
    assert one == [(0.9, a), (0.6, far)] and one[0][1] is a  # the boxes themselves, not copies
    assert boxes.nms_one([(0.9, a), (0.8, b)], iou_max=0.7) == [(0.9, a), (0.8, b)]
    assert boxes.nms_one([(0.8, b), (0.9, a)]) == [(0.9, a)] and boxes.nms_one([]) == []


def test_grid_roundtrip_and_order():
    # 640x480 image, box x 64..320, y 240..480
    grid = boxes.xyxy_to_grid([64, 240, 320, 480], 640, 480)
    assert grid == [500, 100, 1000, 500]  # top, left, bottom, right
    assert boxes.grid_to_xyxy(grid, 640, 480) == [64, 240, 320, 480]


def test_grid_clips_to_image():
    assert boxes.xyxy_to_grid([-5, -5, 700, 500], 640, 480) == [0, 0, 1000, 1000]


def test_coco_to_xyxy():
    assert boxes.coco_to_xyxy([10, 20, 30, 40]) == [10, 20, 40, 60]


@pytest.mark.parametrize(
    ("w", "h", "expected"),
    [
        (640, 480, (640, 480)),
        (640, 427, (640, 432)),
        (427, 640, (432, 640)),
        (500, 333, (640, 432)),
    ],
)
def test_fit_size(w, h, expected):
    assert boxes.fit_size(w, h) == expected


def test_single_instances_skips_multi_and_crowd():
    coco = {
        "categories": [{"id": 11, "name": "fire hydrant"}, {"id": 1, "name": "person"}],
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 640, "height": 480},
            {"id": 2, "file_name": "b.jpg", "width": 640, "height": 480},
            {"id": 3, "file_name": "c.jpg", "width": 640, "height": 480},
        ],
        "annotations": [
            {"image_id": 1, "category_id": 11, "bbox": [0, 0, 64, 48], "iscrowd": 0},
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5], "iscrowd": 0},
            {"image_id": 2, "category_id": 11, "bbox": [0, 0, 5, 5], "iscrowd": 0},
            {"image_id": 2, "category_id": 11, "bbox": [9, 9, 5, 5], "iscrowd": 0},
            {"image_id": 3, "category_id": 11, "bbox": [0, 0, 5, 5], "iscrowd": 1},
        ],
    }
    got = single_instances(coco, "fire hydrant")
    assert got == [Instance(1, "a.jpg", 640, 480, [0, 0, 64, 48])]
    assert got[0].area_frac == pytest.approx(0.01)


def test_parse_box_rel1000_and_fences():
    from agentic_synth.models.vlm import parse_box

    text = '```json\n[\n\t{"bbox_2d": [105, 798, 231, 978], "label": "fire hydrant"}\n]\n```'
    assert parse_box(text, 480, 640) == pytest.approx([50.4, 510.72, 110.88, 625.92])
    assert parse_box('{"bbox": [1, 2, 3, 4]}', 100, 100, scale="pixel") == [1, 2, 3, 4]
    assert parse_box("<think>hmm</think> [10, 20, 30, 40]", 1000, 1000) == [10, 20, 30, 40]
    assert parse_box("no box here", 100, 100) is None
    assert parse_box("[]", 100, 100) is None
    cut = '[{"bbox_2d": [100, 200, 300, 400], "label": "x"}, {"bbox_2d": [500, 2'  # max_tokens
    assert parse_box(cut, 1000, 1000) == [100, 200, 300, 400]
