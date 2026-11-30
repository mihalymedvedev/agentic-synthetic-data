"""Build the COCO few-shot datasets: download the images, write YOLO labels, lists and dataset
files.

Usage: uv run asd-build-data              (--base-size 10000, the default, is what the results used)
Idempotent: images already on disk are not downloaded again.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter

from agentic_synth.data.coco import download_images, ensure_val_images, load_instances
from agentic_synth.data.splits import (
    TARGETS,
    YOLO_DIR,
    Index,
    make_splits,
    write_dataset_yaml,
    write_labels,
    write_list,
)


def instance_counts(index: Index, image_ids: list[int]) -> dict[str, int]:
    c: Counter[str] = Counter()
    for i in image_ids:
        for a in index.anns.get(i, []):
            name = index.names[index.cat_to_cls[a["category_id"]]]
            if name in TARGETS and not a.get("iscrowd"):
                c[name] += 1
    return {t: c[t] for t in TARGETS}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-size", type=int, default=10000, help="images for the base detector")
    p.add_argument("--shots", type=int, nargs="+", default=[20, 50, 100])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args(argv)

    t0 = time.time()
    train = Index.from_coco(load_instances("train2017"))
    val = Index.from_coco(load_instances("val2017"))
    s = make_splits(train, args.base_size, tuple(args.shots), tuple(args.seeds))

    needed = set(s.base_train) | set(s.base_val) | set(s.dev)
    for ids in s.real.values():
        needed |= set(ids)
    files = [train.images[i]["file_name"] for i in sorted(needed)]
    print(f"[data] train2017: {len(files)} images needed", flush=True)
    got = download_images("train2017", files)
    print(f"[data] downloaded {got} new train images ({time.time() - t0:.0f} s)", flush=True)
    ensure_val_images()
    write_labels(train, sorted(needed), "train2017")
    write_labels(val, sorted(val.images), "val2017")

    lists = {
        "base_train": write_list(train, s.base_train, "train2017", "base_train"),
        "base_val": write_list(train, s.base_val, "train2017", "base_val"),
        "dev": write_list(train, s.dev, "train2017", "dev"),
        "test": write_list(val, sorted(val.images), "val2017", "test"),
    }
    write_dataset_yaml("base", lists["base_train"], lists["base_val"], train.names)
    write_dataset_yaml("dev", lists["dev"], lists["dev"], train.names)
    write_dataset_yaml("test", lists["dev"], lists["test"], train.names)  # train key unused

    manifest = {
        "base_train": len(s.base_train),
        "base_val": len(s.base_val),
        "dev": {"images": len(s.dev), "instances": instance_counts(train, s.dev)},
        "test": {"images": len(val.images), "instances": instance_counts(val, sorted(val.images))},
        "fewshot": {},
    }
    for (n, seed), ids in sorted(s.real.items()):
        name = f"ft_n{n}_s{seed}"
        ft = write_list(train, sorted(set(ids) | set(s.replay[(n, seed)])), "train2017", name)
        write_dataset_yaml(name, ft, lists["dev"], train.names)
        manifest["fewshot"][name] = {
            "real_images": len(ids),
            "replay_images": len(s.replay[(n, seed)]),
            "real_instances": instance_counts(train, ids),
            "image_ids": ids,
        }
    (YOLO_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1))
    summary = {k: v for k, v in manifest.items() if k != "fewshot"}
    print(json.dumps(summary, indent=1))
    for name, m in manifest["fewshot"].items():
        print(
            f"[data] {name}: {m['real_images']} real + {m['replay_images']} replay, "
            f"instances {m['real_instances']}"
        )
    print(f"[data] done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
