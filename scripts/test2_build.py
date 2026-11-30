"""D_test2: a second, untouched test set from train2017, much larger than D_test.

D_test (val2017) has scored more than 24 models and has only 60-101 objects per target class, so a
training's seed alone moves its target mean by up to 1.5 points. D_test2 takes every train2017
image with a target class that no list in data/yolo uses (no training, D_dev, D_real seed or
replay set has seen them), about 1300-1500 objects for fire hydrant and stop sign and 600 for
parking meter, plus 10000 images without a target from the seed-0 negatives order, right after
the 5000 of dev_neg5000. Downloads the missing images (about 155 KB each), writes their labels,
data/yolo/test2.txt and test2.yaml, and data/yolo/test2.json with the image ids and counts.

Usage: uv run python scripts/test2_build.py [--negatives 10000]
"""

from __future__ import annotations

import argparse
import json
import random
import time

from agentic_synth.data.build import instance_counts
from agentic_synth.data.coco import download_images, load_instances
from agentic_synth.data.splits import (
    TARGETS,
    YOLO_DIR,
    Index,
    has_target,
    write_dataset_yaml,
    write_labels,
    write_list,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--negatives", type=int, default=10000)
    args = p.parse_args()
    t0 = time.time()
    train = Index.from_coco(load_instances("train2017"))
    used = set()
    for f in YOLO_DIR.glob("*.txt"):
        if f.name != "test2.txt":
            used |= {line.rsplit("/", 1)[1] for line in f.read_text().split()}
    targets = sorted(
        i
        for i in train.images
        if has_target(train, i, TARGETS) and train.images[i]["file_name"] not in used
    )
    negatives = sorted(i for i in train.images if not has_target(train, i, TARGETS))
    random.Random(0).shuffle(negatives)  # the order splits.py and dev_negatives.py drew from
    dev_neg = json.loads((YOLO_DIR / "dev_neg.json").read_text())
    start = dev_neg["from"] + len(dev_neg["image_ids"])
    if negatives[dev_neg["from"] : start] != dev_neg["image_ids"]:
        raise SystemExit("the reconstructed negatives order differs from dev_neg.json")
    neg = negatives[start : start + args.negatives]
    clash = [i for i in neg if train.images[i]["file_name"] in used]
    if clash:
        raise SystemExit(f"{len(clash)} of the new negatives are already in a list")
    ids = sorted(set(targets) | set(neg))
    got = download_images("train2017", [train.images[i]["file_name"] for i in ids])
    print(f"[test2] downloaded {got} images ({time.time() - t0:.0f} s)", flush=True)
    write_labels(train, ids, "train2017")
    lst = write_list(train, ids, "train2017", "test2")
    write_dataset_yaml("test2", lst, lst, train.names)  # train key unused
    counts = instance_counts(train, targets)
    (YOLO_DIR / "test2.json").write_text(
        json.dumps(
            {
                "target_images": len(targets),
                "negatives": len(neg),
                "negatives_from": start,
                "instances": counts,
                "image_ids": ids,
            }
        )
    )
    print(
        f"[test2] {len(targets)} target images ({counts}) + {len(neg)} negatives = {len(ids)} "
        f"images, {time.time() - t0:.0f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
