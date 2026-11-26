"""D_dev with realistic negatives: D_dev + up to 5000 train2017 images without a target class.

D_dev has 600 images, half of them with a target; D_test (val2017) has 5000, and fewer than 200 of
them have one. A false alarm on an image without the class therefore weighs about ten times more
on D_test, and D_dev's AP overstates precision. This adds negatives from the same seed-0 order the
splits were drawn from (src/agentic_synth/data/splits.py): the images right after base_train, so
no model has trained on them and none is in D_dev, D_real or D_test. Downloads the missing images
(about 155 KB each), writes their labels, and writes two evaluation sets:
data/yolo/dev_neg2000.yaml and dev_neg5000.yaml (D_dev + the first 2000 / all 5000).

Usage: uv run python scripts/dev_negatives.py [--n 5000]
"""

from __future__ import annotations

import argparse
import json
import random
import time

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

DEV_NEG, BASE_VAL, BASE_SIZE = 300, 500, 10000  # as built: asd-build-data --base-size 10000


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=5000)
    args = p.parse_args()
    t0 = time.time()
    train = Index.from_coco(load_instances("train2017"))
    negatives = sorted(i for i in train.images if not has_target(train, i, TARGETS))
    random.Random(0).shuffle(negatives)  # the first draw of make_splits' rng
    start = DEV_NEG + BASE_VAL + BASE_SIZE
    names = {train.images[i]["file_name"] for i in negatives[DEV_NEG + BASE_VAL : start]}
    base = {line.rsplit("/", 1)[1] for line in (YOLO_DIR / "base_train.txt").read_text().split()}
    if names != base:
        raise SystemExit("the reconstructed base_train differs from data/yolo/base_train.txt")
    used = set()
    for f in YOLO_DIR.glob("*.txt"):
        if f.name.startswith(("neg", "dev_neg")):  # this script's own lists
            continue
        used |= {line.rsplit("/", 1)[1] for line in f.read_text().split()}
    new = negatives[start : start + args.n]
    clash = [i for i in new if train.images[i]["file_name"] in used]
    if clash:
        raise SystemExit(f"{len(clash)} of the new negatives are already in a list")
    files = [train.images[i]["file_name"] for i in new]
    got = download_images("train2017", files)
    print(f"[neg] downloaded {got} images ({time.time() - t0:.0f} s)", flush=True)
    write_labels(train, new, "train2017")
    dev = json.loads((YOLO_DIR / "dev.yaml").read_text())
    names_list = [dev["names"][str(k)] for k in range(len(dev["names"]))]
    dev_lines = (YOLO_DIR / "dev.txt").read_text().split()
    for k in (2000, args.n):
        neg = write_list(train, new[:k], "train2017", f"neg{k}")
        both = YOLO_DIR / f"dev_neg{k}.txt"
        both.write_text("\n".join(dev_lines + neg.read_text().split()) + "\n")
        write_dataset_yaml(f"dev_neg{k}", both, both, names_list)
        print(f"[neg] {both.name}: {len(dev_lines)} + {k} images", flush=True)
    (YOLO_DIR / "dev_neg.json").write_text(json.dumps({"image_ids": new, "from": start}))


if __name__ == "__main__":
    main()
