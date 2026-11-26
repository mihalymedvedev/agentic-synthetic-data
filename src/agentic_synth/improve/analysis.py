"""What a bear/panda model gets wrong on a split, image by image: predictions once (per-image
detections at conf 0.25), then summaries and contact sheets from them without the GPU.

A false alarm is an image without a bear or panda that gets any detection; Open Images says what
is in each such image (its look-alike kind, or "other" when the label check rejected every box).
A miss is a true box with no detection at IoU 0.5; sizes are the box's share of the image.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

from agentic_synth.boxes import iou
from agentic_synth.data.bears import BEARS_DIR, NAMES
from agentic_synth.detector.bears_eval import CONF, MATCH_IOU

SIZES = (("small", 0.02), ("medium", 0.15), ("large", 1.01))  # box area / image area


def size_of(box: list[float]) -> str:
    area = (box[2] - box[0]) * (box[3] - box[1])
    return next(name for name, hi in SIZES if area < hi)


def kinds(split: str) -> dict[str, str]:
    """The split's images without a bear or panda, by what Open Images says is in them; cached."""
    cache = BEARS_DIR / f"{split}_neg_kinds.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from agentic_synth.data.bears import CSV_DIR, CSV_FOR, NEGATIVES, read_csv
    from agentic_synth.tools.generate import label_path, read_yolo

    images = {}
    for sp, name in CSV_FOR.items():
        images |= read_csv(CSV_DIR / name, sp)
    out = {}
    for p in (BEARS_DIR / f"{split}.txt").read_text().split():
        if read_yolo(label_path(Path(p))):
            continue
        im = images.get(Path(p).stem)
        names = {b.name for b in im.boxes} if im else set()
        out[p] = next((n.lower() for n in NEGATIVES if n in names), "other")
    cache.write_text(json.dumps(out, indent=1))
    return out


def predict(weights: Path, split: str, device: str = "mps") -> list[dict]:
    """[{image, gt: [[cls, xyxy]], dets: [[cls, conf, xyxy]]}] with normalized boxes."""
    from ultralytics import YOLO

    from agentic_synth.tools.generate import label_path, read_yolo

    model = YOLO(str(weights))
    images = (BEARS_DIR / f"{split}.txt").read_text().split()
    out = []
    for k in range(0, len(images), 32):
        batch = images[k : k + 32]
        for img, r in zip(batch, model.predict(batch, conf=CONF, device=device, verbose=False),
                          strict=True):  # fmt: skip
            dets = [[int(c), round(float(f), 3), [round(v, 4) for v in b]] for c, f, b in
                    zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxyn.tolist(),
                        strict=True)]  # fmt: skip
            gt = [[c, list(b)] for c, b in read_yolo(label_path(Path(img)))]
            out.append({"image": img, "gt": gt, "dets": dets})
    return out


def match(p: dict) -> list[dict]:
    """For each true box: what it was detected as (a class name) or 'missed'."""
    out = []
    for c, b in p["gt"]:
        best = max(p["dets"], key=lambda d: iou(d[2], b), default=None)
        hit = best is not None and iou(best[2], b) >= MATCH_IOU
        out.append({"cls": NAMES[c], "size": size_of(b), "box": b,
                    "as": NAMES[best[0]] if hit else "missed"})  # fmt: skip
    return out


def summary(preds: list[dict], neg_kind: dict[str, str]) -> dict:
    """False alarms overall and by kind; misses by class and size; bear/panda mix-ups."""
    fa: dict[str, list[int]] = {}
    miss: dict[str, list[int]] = {}
    mixed = {"panda_as_bear": 0, "bear_as_panda": 0}
    for p in preds:
        if not p["gt"]:
            k = neg_kind.get(p["image"], "other")
            fa.setdefault(k, [0, 0])
            fa[k][0] += bool(p["dets"])
            fa[k][1] += 1
            continue
        for m in match(p):
            for key in (m["cls"], f"{m['cls']}, {m['size']}"):
                miss.setdefault(key, [0, 0])
                miss[key][0] += m["as"] == "missed"
                miss[key][1] += 1
            if m["as"] not in ("missed", m["cls"]):
                mixed[f"{m['cls']}_as_{m['as']}"] += 1
    n_fa = sum(v[0] for v in fa.values())
    n_neg = sum(v[1] for v in fa.values())
    n_miss = sum(miss[c][0] for c in NAMES if c in miss)
    n_box = sum(miss[c][1] for c in NAMES if c in miss)
    return {"fa": 100 * n_fa / max(1, n_neg), "fa_n": [n_fa, n_neg],
            "fa_by_kind": dict(sorted(fa.items(), key=lambda kv: -kv[1][0] / max(1, kv[1][1]))),
            "missed": 100 * n_miss / max(1, n_box), "missed_n": [n_miss, n_box],
            "missed_by": miss, "mixed": mixed}  # fmt: skip


def kind_words(what: str, kind: str, neg_kind: dict[str, str]) -> frozenset[str]:
    """What a `kind` narrows the failures to, in any case and spacing. False alarms: one of the
    split's kinds, as summary() lists them. Missed and confused: a class, a size or both, also
    as summary() writes the pair ("bear, large"). ValueError, with the kinds there are, for one
    that names none of them, or two classes or two sizes ("bear panda", "small large"), which
    no box is: an answer of "none" would be read as no such failures."""
    kind = " ".join(kind.lower().split())
    if not kind:
        return frozenset()
    if what == "false_alarms":
        known = {*neg_kind.values(), "other"}
        words = frozenset({kind})
    else:
        sizes = {name for name, _ in SIZES}
        known = {*NAMES, *sizes}
        words = frozenset(re.findall(r"[a-z]+", kind))
        if len(words & set(NAMES)) > 1 or len(words & sizes) > 1:
            raise ValueError(
                f"kind {kind!r} names more than one class or size; give one class, one size or "
                f"both, of: {', '.join(sorted(known))}"
            )
    if not words or not words <= known:
        raise ValueError(f"kind {kind!r} is none of: {', '.join(sorted(known))}")
    return words


def failures(preds: list[dict], neg_kind: dict[str, str], what: str, kind: str = "") -> list[dict]:
    """The worst cases first. false_alarms: images without a target that got a detection (most
    confident first); missed: true boxes with no detection (largest first); confused: a bear
    detected as panda or the other way round. `kind` narrows them (kind_words)."""
    words = kind_words(what, kind, neg_kind)
    out = []
    for p in preds:
        if what == "false_alarms" and not p["gt"] and p["dets"]:
            k = neg_kind.get(p["image"], "other")
            if words <= {k}:
                top = max(d[1] for d in p["dets"])
                out.append(p | {"why": k, "rank": top})
        elif what in ("missed", "confused") and p["gt"]:
            for m in match(p):
                bad = (
                    m["as"] == "missed" if what == "missed" else m["as"] not in ("missed", m["cls"])
                )
                if bad and words <= {m["cls"], m["size"]}:
                    area = (m["box"][2] - m["box"][0]) * (m["box"][3] - m["box"][1])
                    out.append(p | {"why": f"{m['cls']} ({m['size']})" + (
                        f" as {m['as']}" if what == "confused" else ""), "rank": area,
                        "focus": m["box"]})  # fmt: skip
    return sorted(out, key=lambda x: -x["rank"])


def success(d_fa: list[float], d_ap: float) -> bool:
    """The success rule, fixed before the runs: on D_test, against the control, fewer false
    alarms on average and on at least 2 of the 3 data seeds, with a mean AP at most 1 point
    lower. d_fa: the run's false alarms minus the control's on each data seed, in points, both
    counted at confidence 0.25 (CONF), not at equal recall; d_ap: the mean difference of AP50-95
    x 100 over the data seeds."""
    return sum(d_fa) / len(d_fa) < 0 and sum(x < 0 for x in d_fa) >= 2 and d_ap >= -1


def sheet(items: list[dict], title: str, tile: int = 300, cols: int = 4) -> bytes:
    """A PNG grid: true boxes in green, detections in red (bear) or orange (panda) with their
    confidence, each tile captioned with items[i]['why']."""
    import math

    from PIL import Image, ImageDraw

    rows = max(1, math.ceil(len(items) / cols))
    head = 28
    img = Image.new("RGB", (cols * tile, head + rows * (tile + 22)), (250, 250, 248))
    draw = ImageDraw.Draw(img)
    draw.text((8, 8), title, fill=(20, 20, 20))
    colors = {0: (214, 40, 40), 1: (230, 130, 20)}
    for k, it in enumerate(items):
        im = Image.open(it["image"]).convert("RGB")
        w, h = im.size
        s = (tile - 6) / max(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))))
        d = ImageDraw.Draw(im)
        for _, b in it.get("gt", []):
            d.rectangle([b[0] * im.width, b[1] * im.height, b[2] * im.width, b[3] * im.height],
                        outline=(40, 170, 60), width=3)  # fmt: skip
        for c, conf, b in it.get("dets", []):
            box = [b[0] * im.width, b[1] * im.height, b[2] * im.width, b[3] * im.height]
            d.rectangle(box, outline=colors.get(c, (200, 0, 200)), width=3)
            d.text((box[0] + 3, box[1] + 2), f"{NAMES[c]} {conf:.2f}", fill=colors.get(c))
        x, y = (k % cols) * tile + 3, head + (k // cols) * (tile + 22)
        img.paste(im, (x, y))
        draw.text((x, y + tile - 2), str(it.get("why", ""))[:44], fill=(40, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
