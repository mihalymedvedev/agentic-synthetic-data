"""Box formats and overlap.

Three formats meet in this project:
- COCO annotations: [x, y, width, height] in pixels.
- Detectors (OWLv2, YOLO) and IoU: [x1, y1, x2, y2] in pixels ("xyxy").
- FLUX 3 Klein prompts: [top, left, bottom, right] on a 0-1000 grid ("grid").
"""

from __future__ import annotations

Box = list[float]


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two xyxy boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def containment(a: Box, b: Box) -> float:
    """Intersection over the smaller box: 1.0 when one box lies inside the other."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def nms(hits: list[tuple], iou_max: float = 0.5, contain_max: float = 1.01) -> list[tuple]:
    """Class-aware NMS over (score, class, xyxy) tuples, best first. With contain_max < 1, a box
    mostly inside (or around) a better one of the same class is dropped too: OWLv2 often gives
    one box for a parking meter's head and another for head and pole."""
    kept: list[tuple] = []
    for h in sorted(hits, key=lambda h: h[0], reverse=True):
        if all(
            k[1] != h[1] or (iou(k[2], h[2]) < iou_max and containment(k[2], h[2]) < contain_max)
            for k in kept
        ):
            kept.append(h)
    return kept


def nms_one(hits: list[tuple[float, Box]], iou_max: float = 0.5) -> list[tuple[float, Box]]:
    """NMS over the (score, xyxy) hits of one label, as OWLv2 gives them for one query: the best
    first, without the boxes that overlap a better one."""
    return [(s, b) for s, _, b in nms([(s, 0, b) for s, b in hits], iou_max)]


def match(preds: list[tuple], gts: list[tuple], iou_min: float = 0.5) -> tuple[int, int, int]:
    """Greedy, class-aware: (score, class, xyxy) predictions vs (class, xyxy) ground truth.
    Returns (true positives, false positives, false negatives)."""
    used: set[int] = set()
    tp = 0
    for _, c, box in sorted(preds, key=lambda p: p[0], reverse=True):
        best, best_iou = None, iou_min
        for j, (gc, gbox) in enumerate(gts):
            if j not in used and gc == c and (v := iou(box, gbox)) >= best_iou:
                best, best_iou = j, v
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(preds) - tp, len(gts) - tp


def coco_to_xyxy(bbox: Box) -> Box:
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def xyxy_to_grid(box: Box, width: int, height: int) -> list[int]:
    """Pixel xyxy -> FLUX 3 [top, left, bottom, right] on 0-1000, clipped to the image."""
    x1, y1, x2, y2 = box

    def g(v: float, size: int) -> int:
        return min(1000, max(0, round(v * 1000 / size)))

    return [g(y1, height), g(x1, width), g(y2, height), g(x2, width)]


def grid_to_xyxy(grid: list[int], width: int, height: int) -> Box:
    top, left, bottom, right = grid
    return [left * width / 1000, top * height / 1000, right * width / 1000, bottom * height / 1000]


def fit_size(width: int, height: int, long_side: int = 640, multiple: int = 16) -> tuple[int, int]:
    """Scale (width, height) so the long side is `long_side`, both rounded to `multiple`."""
    scale = long_side / max(width, height)

    def r(v: float) -> int:
        return max(multiple, round(v * scale / multiple) * multiple)

    return r(width), r(height)
