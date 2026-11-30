"""Experiment B: a new two-class detector (bear, panda) from Open Images V7, in YOLO format.

The few-shot experiment improves rare classes the detector already has. This one teaches it a
label set it does not have: a 2-class head on top of the base detector.

Open Images puts Panda and Teddy bear under Bear in its class hierarchy, so a "Bear" box can be a
panda or a teddy bear annotated at the parent level. A Bear box that overlaps a child box
(Brown bear, Polar bear, Panda, Teddy bear) with IoU >= 0.5 is a duplicate and is dropped.
Images with a group-of or depiction (drawing, statue) bear or panda box are left out.

Sets:
- test: D_test, official OI test images first, filled up from OI train.
- dev: D_dev, official OI validation first, filled up from OI train. The agent sees this.
- real_n{N}_s{seed}: D_real, N images per class from OI train, nested over N.
- negatives: images with none of the bear classes but a look-alike (teddy bear, red panda,
  raccoon, skunk, cattle, dog, cat). Every set gets some, in one of two ways:
  - D_test and D_dev take theirs from the seven classes in turn (_take_negatives), so each
    class gets about as many images, the rare ones too. scripts/build_val.py does the same
    for D_val.
  - The training sets do not. neg_s{seed} is NEG_TRAIN images sampled from the whole pool that
    is left (real_sets), each image as likely as any other, so it has the classes as often as
    Open Images' train set does: dogs and cats are 88% of that pool, and red pandas, raccoons
    and skunks under 2% together. The manifest counts both (pool_neg_by_kind,
    negatives_by_kind).
  Every training arm of a data seed gets the same neg_s{seed}, so arms differ only in their
  bear/panda images.
D_test, D_dev and the training images share no image. The training sets do: N = 10 is part of
N = 50, and the data seeds are separate draws from one pool, so two seeds have some images in
common.

The sets the experiments used are published as lists of image ids, data/yolo_bears/ids/<set>.txt
(one image per line: <Open Images split>/<image id>), as they were after the label fixes. The
build makes the sets from these lists:
- An image that can no longer be downloaded only leaves the sets it is in, and the manifest
  lists it.
- The sets are drawn as well, for the manifest's pool sizes and to say whether these annotation
  files still give the published sets. Where they do not, the published set is the one built.
- An image that label_fixes.json has come to drop since the lists were written leaves its sets
  too, with a warning.
- With only some of the lists there, the build stops. With none, it draws the sets and writes
  the lists, as --draw does.

--draw draws the sets anew and writes all the lists. In a draw, an image that cannot be
downloaded is taken out of its pool and every set is drawn again. The pools are shuffled one
after the other from one random stream, so that pool's order and every later pool's change, and
with them the sets: as a rule D_test too, although it is drawn first, because it is filled up
from the same OI train pools.

Usage: uv run asd-build-bears [--draw]   (the annotation files in data/oi/csv: docs/reproduce.md)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from agentic_synth.boxes import iou
from agentic_synth.data.splits import YOLO_DIR

OI_DIR = YOLO_DIR.parent / "oi"
CSV_DIR = OI_DIR / "csv"
IMAGES_DIR = OI_DIR / "images"
LABELS_DIR = OI_DIR / "labels"
BEARS_DIR = YOLO_DIR.parent / "yolo_bears"
IDS_DIR = BEARS_DIR / "ids"  # the published sets, in git
URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"
CSV_FOR = {
    "train": "train-annotations-bbox-subset.csv",
    "validation": "validation-annotations-bbox.csv",
    "test": "test-annotations-bbox.csv",
}

NAMES = ("bear", "panda")
MIDS = {
    "/m/01dws": "Bear",
    "/m/01dxs": "Brown bear",
    "/m/0633h": "Polar bear",
    "/m/03bj1": "Panda",
    "/m/0kmg4": "Teddy bear",
    "/m/06l9r": "Red panda",
    "/m/0dq75": "Raccoon",
    "/m/0km7z": "Skunk",
    "/m/01xq0k1": "Cattle",
    "/m/0bt9lr": "Dog",
    "/m/01yrx": "Cat",
}
CLASS_OF = {"Bear": 0, "Brown bear": 0, "Polar bear": 0, "Panda": 1}
CHILDREN = ("Brown bear", "Polar bear", "Panda", "Teddy bear")
NEGATIVES = ("Teddy bear", "Red panda", "Raccoon", "Skunk", "Cattle", "Dog", "Cat")  # hard first
DUP_IOU = 0.5

TEST_PER_CLASS = 150
DEV_PER_CLASS = 50
NEG_TEST = 300
NEG_DEV = 100
NEG_TRAIN = 200
SHOTS = (10, 50)
SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class Box:
    name: str
    xyxy: tuple[float, float, float, float]  # normalised
    group: bool = False
    depiction: bool = False


@dataclass
class Image:
    image_id: str
    split: str  # OI split: train / validation / test
    boxes: list[Box] = field(default_factory=list)


def resolve(boxes: list[Box]) -> tuple[list[tuple[int, tuple[float, ...]]] | None, int]:
    """(YOLO-class boxes, Bear duplicates dropped); None if a bear or panda box is unusable."""
    targets = [b for b in boxes if b.name in CLASS_OF]
    if any(b.group or b.depiction for b in targets):
        return None, 0
    children = [b for b in boxes if b.name in CHILDREN]
    out, dropped = [], 0
    for b in targets:
        if b.name == "Bear" and any(iou(b.xyxy, c.xyxy) >= DUP_IOU for c in children):
            dropped += 1
            continue
        out.append((CLASS_OF[b.name], b.xyxy))
    return out, dropped


def read_csv(path: Path, split: str) -> dict[str, Image]:
    images: dict[str, Image] = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            name = MIDS.get(r["LabelName"])
            if name is None:
                continue
            im = images.setdefault(r["ImageID"], Image(r["ImageID"], split))
            xyxy = (float(r["XMin"]), float(r["YMin"]), float(r["XMax"]), float(r["YMax"]))
            im.boxes.append(Box(name, xyxy, r["IsGroupOf"] == "1", r["IsDepiction"] == "1"))
    return images


@dataclass
class Pools:
    """Usable images by class (bear / panda / one negative class), with their labels."""

    by_class: dict[str, list[Image]]
    labels: dict[str, list[tuple[int, tuple[float, ...]]]]
    excluded: int = 0
    dup_dropped: int = 0


def build_pools(images: dict[str, Image]) -> Pools:
    by_class: dict[str, list[Image]] = defaultdict(list)
    labels: dict[str, list] = {}
    excluded = dup = 0
    for im in sorted(images.values(), key=lambda i: i.image_id):
        names = {b.name for b in im.boxes}
        if names & CLASS_OF.keys():
            lab, d = resolve(im.boxes)
            dup += d
            if lab is None or not lab:
                excluded += 1
                continue
            labels[im.image_id] = lab
            # an image with both goes to the rarer class
            by_class["panda" if any(c == 1 for c, _ in lab) else "bear"].append(im)
        else:
            neg = next(n for n in NEGATIVES if n in names)
            labels[im.image_id] = []
            by_class[neg].append(im)
    return Pools(dict(by_class), labels, excluded, dup)


def kind_of(im: Image) -> str:
    """What an image with no bear or panda shows: the first of NEGATIVES that Open Images boxes
    in it, as build_pools files it. "other" if it boxes none of them: an image that had only
    bear or panda boxes, all of which the label fixes removed."""
    names = {b.name for b in im.boxes}
    return next((n for n in NEGATIVES if n in names), "other")


def by_kind(images: list[Image], labels: dict) -> dict[str, int]:
    """The images of a set that have no bear or panda box, counted by kind_of: NEGATIVES in
    their order, then "other". A kind the set has no image of is left out."""
    n: dict[str, int] = defaultdict(int)
    for im in images:
        if not labels[im.image_id]:
            n[kind_of(im)] += 1
    return {k: n[k] for k in (*NEGATIVES, "other") if k in n}


def _ordered(images: list[Image], first: str, rng: random.Random) -> list[Image]:
    """Images of OI split `first` (shuffled), then OI train (shuffled)."""
    a = [i for i in images if i.split == first]
    b = [i for i in images if i.split == "train"]
    rng.shuffle(a)
    rng.shuffle(b)
    return a + b


def _take(pool: list[Image], n: int, used: set[str]) -> list[Image]:
    out = [i for i in pool if i.image_id not in used][:n]
    used.update(i.image_id for i in out)
    return out


def _take_negatives(pools: Pools, n: int, first: str, used: set[str], rng) -> list[Image]:
    """Round-robin over the negative classes, hardest first, until n images."""
    queues = {
        c: [i for i in _ordered(pools.by_class.get(c, []), first, rng) if i.image_id not in used]
        for c in NEGATIVES
    }
    out: list[Image] = []
    while len(out) < n and any(queues.values()):
        for c in NEGATIVES:
            if queues[c] and len(out) < n:
                out.append(queues[c].pop(0))
    used.update(i.image_id for i in out)
    return out


def make_sets(pools: Pools, seed: int = 0) -> dict[str, list[Image]]:
    """test / dev / real pools per class / negatives; deterministic for a seed."""
    rng = random.Random(seed)
    used: set[str] = set()
    sets: dict[str, list[Image]] = {"test": [], "dev": []}
    for cls in NAMES:
        sets["test"] += _take(_ordered(pools.by_class[cls], "test", rng), TEST_PER_CLASS, used)
    sets["test"] += _take_negatives(pools, NEG_TEST, "test", used, rng)
    for cls in NAMES:
        sets["dev"] += _take(_ordered(pools.by_class[cls], "validation", rng), DEV_PER_CLASS, used)
    sets["dev"] += _take_negatives(pools, NEG_DEV, "validation", used, rng)
    for cls in NAMES:
        sets[f"pool_{cls}"] = [
            i for i in pools.by_class[cls] if i.split == "train" and i.image_id not in used
        ]
    sets["pool_neg"] = [
        i
        for c in NEGATIVES
        for i in pools.by_class.get(c, [])
        if i.split == "train" and i.image_id not in used
    ]
    return sets


def real_sets(sets: dict[str, list[Image]]) -> dict[str, list[Image]]:
    """real_n{N}_s{seed} (nested over N) and neg_s{seed}: NEG_TRAIN images sampled from the
    whole look-alike pool, each as likely as any other. So a training set has the look-alike
    classes as often as the pool does, mostly dogs and cats; it does not get as many of each
    class, as D_test and D_dev do (_take_negatives)."""
    out = {}
    for s in SEEDS:
        rng = random.Random(1000 + s)
        picks = {c: rng.sample(sets[f"pool_{c}"], max(SHOTS)) for c in NAMES}
        for n in SHOTS:
            out[f"real_n{n}_s{s}"] = [i for c in NAMES for i in picks[c][:n]]
        out[f"neg_s{s}"] = rng.sample(sets["pool_neg"], NEG_TRAIN)
    return out


def set_names() -> list[str]:
    """The sets of a build, in the manifest's order."""
    per_seed = ([*(f"real_n{n}_s{s}" for n in SHOTS), f"neg_s{s}"] for s in SEEDS)
    return ["test", "dev", *(name for names in per_seed for name in names)]


def set_counts(name: str) -> dict[str, int]:
    """A built set's counts, as its build wrote them into the manifest: images, negative_images
    (photos with no bear or panda) and, for each class, its boxes and the images that show it.
    "val" is D_val, which has a manifest of its own (scripts/build_val.py)."""
    if name == "val":
        return json.loads((BEARS_DIR / "val_manifest.json").read_text())["counts"]
    return json.loads((BEARS_DIR / "manifest.json").read_text())["sets"][name]


def photos(name: str) -> tuple[int, int, int, int]:
    """A photo set as the servers' task texts give it: its photos, those with a bear or panda,
    the bears and pandas on them, and the photos with neither. From the manifests the builds
    wrote (set_counts), so the texts say what the sets are."""
    c = set_counts(name)
    with_target = c["images"] - c["negative_images"]
    return c["images"], with_target, sum(c[f"{x}_boxes"] for x in NAMES), c["negative_images"]


def write_ids(name: str, images: list[Image]) -> None:
    """Publish a set: one image per line, <Open Images split>/<image id>, in the set's order.
    The line is also the image's place on Open Images' server (URL)."""
    IDS_DIR.mkdir(parents=True, exist_ok=True)
    (IDS_DIR / f"{name}.txt").write_text("".join(f"{i.split}/{i.image_id}\n" for i in images))


def published_ids(but: str = "") -> set[str]:
    """The image ids of every published set (ids/*.txt), all but the set `but`."""
    lists = [f for f in sorted(IDS_DIR.glob("*.txt")) if f.stem != but]
    return {line.partition("/")[2] for f in lists for line in f.read_text().split()}


def pinned(name: str, pools: Pools, images: dict[str, Image]) -> list[Image] | None:
    """A published set as the annotation files' images, in the published order; None if the set
    is not published. An image cannot be labelled if the annotation files do not have it under
    that Open Images split, or have no usable box for it (pools.labels): the build stops."""
    f = IDS_DIR / f"{name}.txt"
    if not f.exists():
        return None
    out, unknown = [], []
    for line in f.read_text().split():
        split, _, image_id = line.partition("/")
        im = images.get(image_id)
        if im is None or im.split != split or image_id not in pools.labels:
            unknown.append(line)
        else:
            out.append(im)
    if unknown:
        raise SystemExit(
            f"[bears] {f}: {len(unknown)} of its images are not in the annotation files in "
            f"{CSV_DIR}, or have no usable box there (the first: {unknown[0]}). Are the three "
            "files there, and is the train file's subset whole (scripts/oi_subset.py)?"
        )
    return out


FIXES = BEARS_DIR / "label_fixes.json"


def apply_fixes(sets: dict[str, list[Image]], labels: dict, fixes: dict) -> dict[str, int]:
    """Reviewed corrections of the Open Images labels (scripts/archive/bears_label_check.py).

    fixes = {"relabel": [[image_id, box, "bear" | "panda"]], "drop_box": [[image_id, box]],
             "drop_image": [image_id]}. Box indices are positions in the resolved label list.
    drop_box: not a bear or panda (red panda, wolverine, ...); the animal stays in the image as
    background. drop_image: toy, costume, statue or unclear; the image leaves its set.
    """
    for image_id, k, name in fixes.get("relabel", []):
        _, box = labels[image_id][k]
        labels[image_id][k] = (NAMES.index(name), box)
    drop: dict[str, set[int]] = defaultdict(set)
    for image_id, k in fixes.get("drop_box", []):
        drop[image_id].add(k)
    for image_id, ks in drop.items():
        labels[image_id] = [b for k, b in enumerate(labels[image_id]) if k not in ks]
    gone = set(fixes.get("drop_image", []))
    for name in sets:
        if not name.startswith("pool_"):
            sets[name] = [i for i in sets[name] if i.image_id not in gone]
    return {
        "relabel": len(fixes.get("relabel", [])),
        "drop_box": len(fixes.get("drop_box", [])),
        "drop_image": len(gone),
    }


# ---- IO -----------------------------------------------------------------------------------


def image_path(image_id: str) -> Path:
    return IMAGES_DIR / f"{image_id}.jpg"


def download(im: Image, retries: int = 3) -> str:
    """'ok' / 'cached' / 'rotated' (EXIF orientation, dropped) / 'failed'."""
    from PIL import Image as PILImage

    out = image_path(im.image_id)
    if not out.exists():
        for k in range(retries):
            try:
                with urllib.request.urlopen(
                    URL.format(split=im.split, image_id=im.image_id), timeout=30
                ) as r:
                    data = r.read()
                tmp = out.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.rename(out)
                break
            except OSError:
                time.sleep(2 * (k + 1))
        else:
            return "failed"
        status = "ok"
    else:
        status = "cached"
    try:
        with PILImage.open(out) as pil:
            pil.verify()
        with PILImage.open(out) as pil:
            # boxes are relative to the upright image; skip the few with an EXIF rotation
            if pil.getexif().get(0x0112, 1) != 1:
                return "rotated"
    except Exception:
        out.unlink(missing_ok=True)
        return "failed"
    return status


def write_label(image_id: str, boxes: list[tuple[int, tuple[float, ...]]]) -> None:
    lines = []
    for c, (x0, y0, x1, y1) in boxes:
        x0, y0, x1, y1 = (min(1.0, max(0.0, v)) for v in (x0, y0, x1, y1))
        if x1 > x0 and y1 > y0:
            lines.append(f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}")
    (LABELS_DIR / f"{image_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def write_list(name: str, images: list[Image]) -> Path:
    out = BEARS_DIR / f"{name}.txt"
    out.write_text("\n".join(str(image_path(i.image_id)) for i in images) + "\n")
    return out


def write_yaml(name: str, train: Path, val: Path) -> Path:
    out = BEARS_DIR / f"{name}.yaml"
    out.write_text(
        json.dumps({"train": str(train), "val": str(val), "names": dict(enumerate(NAMES))})
    )
    return out


def _count(images: list[Image], labels: dict) -> dict[str, int]:
    n = {"images": len(images), "negative_images": 0} | {f"{c}_boxes": 0 for c in NAMES}
    for c in NAMES:
        n[f"{c}_images"] = 0
    for im in images:
        lab = labels[im.image_id]
        if not lab:
            n["negative_images"] += 1
        for c in {c for c, _ in lab}:
            n[f"{NAMES[c]}_images"] += 1
        for c, _ in lab:
            n[f"{NAMES[c]}_boxes"] += 1
    return n


def fetch(images: list[Image], workers: int, status: dict[str, str]) -> set[str]:
    """Download the images that have no status yet (status: download()'s answer for each image
    id). The ids of all `images` that cannot be used: failed or rotated."""
    todo = [i for i in {i.image_id: i for i in images}.values() if i.image_id not in status]
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for im, st in zip(todo, ex.map(download, todo), strict=True):
            status[im.image_id] = st
    bad = {i.image_id for i in images if status[i.image_id] in ("failed", "rotated")}
    print(
        f"[bears] {len(todo)} images fetched in {time.time() - t0:.0f} s, {len(bad)} unusable",
        flush=True,
    )
    return bad


def used(sets: dict[str, list[Image]]) -> list[Image]:
    """Every image of the sets that are not pools."""
    return [i for k, v in sets.items() if not k.startswith("pool_") for i in v]


def draw_sets(pools: Pools, workers: int, status: dict[str, str]) -> dict[str, list[Image]]:
    """Draw the sets, download, then redraw without the images that failed, so sizes hold. Each
    redraw shuffles pools that have lost images, so it changes every set."""
    bad: set[str] = set()
    for _ in range(3):
        for c in pools.by_class:
            pools.by_class[c] = [i for i in pools.by_class[c] if i.image_id not in bad]
        sets = make_sets(pools)
        sets |= real_sets(sets)
        new_bad = fetch(used(sets), workers, status)
        if not new_bad:
            return sets
        bad |= new_bad
    raise SystemExit(f"[bears] still {len(new_bad)} unusable images after 3 rounds")


def published_sets(
    pools: Pools, images: dict[str, Image], fixes: dict | None, workers: int, status: dict[str, str]
) -> tuple[dict, dict, dict[str, list[str]], dict[str, list[str]]]:
    """The published sets (ids/), with the label fixes applied: (sets, the fixes' counts, the
    images of each set that could not be downloaded, the images of each set that the fixes drop
    although its list still has them).
    - The sets are drawn too, for the manifest's pool sizes and as a check: the same annotation
      files give the published sets again. Where they do not, the published set is used.
    - The lists were written after the fixes, so they have none of the images the fixes drop. An
      image the fixes have come to drop since leaves its set here as well: every fix the
      manifest counts is one the built sets have.
    - An image that cannot be downloaded leaves its set, and nothing else changes."""
    sets = make_sets(pools)
    sets |= real_sets(sets)
    fixed = apply_fixes(sets, pools.labels, fixes) if fixes is not None else {}
    gone = set((fixes or {}).get("drop_image", []))
    differ, dropped = [], {}
    for name in set_names():
        pin = pinned(name, pools, images)
        late = [i.image_id for i in pin if i.image_id in gone]
        if late:
            dropped[name] = late
            pin = [i for i in pin if i.image_id not in gone]
        if [i.image_id for i in pin] != [i.image_id for i in sets[name]]:
            differ.append(name)
            sets[name] = pin
    if dropped:
        print(
            f"[bears] WARNING: label_fixes.json drops images that the published lists still "
            f"have, and they were left out of their sets: {dropped}. These sets are no longer "
            "the experiments' sets; the manifest lists the images."
        )
    if differ:
        print(
            f"[bears] drawn from these annotation files, {len(differ)} of {len(set_names())} "
            f"sets come out with other images than the published ones ({', '.join(differ)}): "
            "the published sets are used"
        )
    bad = fetch(used(sets), workers, status)
    missing = {}
    for name in set_names():
        gone = [i.image_id for i in sets[name] if i.image_id in bad]
        if gone:
            missing[name] = gone
            sets[name] = [i for i in sets[name] if i.image_id not in bad]
    if missing:
        print(
            f"[bears] WARNING: {len(bad)} published images could not be downloaded or are "
            f"rotated now, and were left out of their sets: {missing}. These sets are no "
            "longer the experiments' sets; the manifest lists the images."
        )
    return sets, fixed, missing, dropped


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Bear/panda sets from Open Images V7.")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument(
        "--draw",
        action="store_true",
        help="draw the sets anew and write their lists to data/yolo_bears/ids/, in "
        "place of building the published sets from those lists",
    )
    args = p.parse_args(argv)
    for d in (IMAGES_DIR, LABELS_DIR, BEARS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    images: dict[str, Image] = {}
    for split, name in CSV_FOR.items():
        images |= read_csv(CSV_DIR / name, split)
    pools = build_pools(images)
    print("[bears] usable: " + ", ".join(f"{k} {len(v)}" for k, v in pools.by_class.items()))
    print(
        f"[bears] excluded {pools.excluded} images (group-of / depiction), "
        f"dropped {pools.dup_dropped} duplicate Bear boxes"
    )

    fixes = json.loads(FIXES.read_text()) if FIXES.exists() else None
    status: dict[str, str] = {}
    missing: dict[str, list[str]] = {}
    dropped: dict[str, list[str]] = {}
    lost = [k for k in set_names() if not (IDS_DIR / f"{k}.txt").exists()]
    if lost and len(lost) < len(set_names()) and not args.draw:
        raise SystemExit(
            f"[bears] {len(lost)} of the {len(set_names())} published lists are missing in "
            f"{IDS_DIR} ({', '.join(lost)}). Put them back (they are in git). --draw draws "
            "every set anew instead and writes over all the lists: the sets are then no longer "
            "the experiments' sets."
        )
    draw = args.draw or bool(lost)
    if draw:
        if not args.draw:
            print(f"[bears] no published lists in {IDS_DIR}: the sets are drawn")
        sets = draw_sets(pools, args.workers, status)
        need = [i.image_id for i in used(sets)]  # the images the fixes drop get a label too
        fixed = apply_fixes(sets, pools.labels, fixes) if fixes is not None else {}
    else:
        sets, fixed, missing, dropped = published_sets(pools, images, fixes, args.workers, status)
        need = [i.image_id for i in used(sets)]
    if fixed:
        print(f"[bears] label fixes applied: {fixed}")
    for image_id in dict.fromkeys(need):
        write_label(image_id, pools.labels[image_id])
    test, dev = write_list("test", sets["test"]), write_list("dev", sets["dev"])
    write_yaml("test", dev, test)
    write_yaml("dev", dev, dev)
    for s in SEEDS:
        for n in SHOTS:
            name = f"ft_real_n{n}_s{s}"
            write_yaml(name, write_list(name, sets[f"real_n{n}_s{s}"] + sets[f"neg_s{s}"]), dev)
        write_list(f"neg_s{s}", sets[f"neg_s{s}"])

    counts = {k: _count(v, pools.labels) for k, v in sets.items() if not k.startswith("pool_")}
    manifest = {
        "source": "Open Images V7 (boxes CC BY 4.0; images CC BY 2.0 per image, not redistributed)",
        "names": list(NAMES),
        "excluded_group_or_depiction": pools.excluded,
        "duplicate_bear_boxes_dropped": pools.dup_dropped,
        "label_fixes": fixed,
        "unusable": {
            st: sum(1 for v in status.values() if v == st) for st in ("failed", "rotated")
        },
        "pool_sizes": {k: len(v) for k, v in sets.items() if k.startswith("pool_")},
        # the look-alike pool the training sets' negatives are sampled from, and each set's
        # images without a bear or panda, by what they show
        "pool_neg_by_kind": by_kind(sets["pool_neg"], pools.labels),
        "sets": counts,
        "negatives_by_kind": {
            k: kinds
            for k, v in sets.items()
            if not k.startswith("pool_") and (kinds := by_kind(v, pools.labels))
        },
        "oi_split_of_test": {s: sum(1 for i in sets["test"] if i.split == s) for s in CSV_FOR},
        "oi_split_of_dev": {s: sum(1 for i in sets["dev"] if i.split == s) for s in CSV_FOR},
    }
    if missing:
        manifest["missing"] = missing
    if dropped:
        manifest["dropped_since_published"] = dropped
    (BEARS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if draw:
        for name in set_names():
            write_ids(name, sets[name])
    for k in ("test", "dev", f"real_n{max(SHOTS)}_s{SEEDS[0]}", f"neg_s{SEEDS[0]}"):
        print(f"[bears] {k}: {counts[k]}")
    print(f"[bears] wrote {BEARS_DIR}" + (f" and the sets' lists in {IDS_DIR}" if draw else ""))
