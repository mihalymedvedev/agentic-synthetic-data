"""D_val for Experiment B: a second dev split, for deciding, not for looking.

The data agent looks at D_dev's failures, so D_dev scores favour image sets aimed at D_dev's own
photos. In the round-based runs the agent decides whether a round helped on D_val instead: it
gets D_val's numbers, never its images.

D_val comes from Open Images train images that no other set uses: not D_test, not D_dev, not
the real images or negatives of any data seed. The other sets are the published ones, the lists
in data/yolo_bears/ids/, and not a new draw of them; the images the label fixes dropped from
those sets are left out as well. 90 bears, 90 pandas (nearly all the free pandas) and 200
images without either, round-robin over the look-alike kinds, hardest first.

The D_val the runs used is published as a list of image ids, data/yolo_bears/ids/val.txt, and
the build reads it: an image that can no longer be downloaded then only leaves the set. --draw
draws D_val anew, as it was first made, and writes the list (data/bears.py has the reasons).
Either way the build stops if D_val shares an image with another published set.

Usage: uv run python scripts/build_val.py [--draw]   -> data/yolo_bears/val.txt, val.yaml
"""

from __future__ import annotations

import argparse
import json
import random

from agentic_synth.data import bears as B

PER_CLASS = 90
NEG = 200
SEED = 77


def taken() -> set[str]:
    """The image ids D_val may not use: every image of the other published sets (ids/*.txt, all
    but val.txt), and the images the label fixes dropped from them (toys, statues, unclear
    ones), which the lists no longer have. The published sets, not a new draw of them: a draw
    from other annotation files, or with an image gone from the server, gives other sets."""
    lost = [k for k in B.set_names() if not (B.IDS_DIR / f"{k}.txt").exists()]
    if lost:
        raise SystemExit(
            f"[val] D_val is drawn from the images the other sets leave, and {len(lost)} of "
            f"their lists are missing in {B.IDS_DIR} ({', '.join(lost)}). Build the sets first: "
            "uv run asd-build-bears"
        )
    fixes = json.loads(B.FIXES.read_text()) if B.FIXES.exists() else {}
    return B.published_ids(but="val") | set(fixes.get("drop_image", []))


def draw(pools: B.Pools, used: set[str]) -> tuple[list[B.Image], int]:
    """D_val drawn from the Open Images train images whose id is not in `used` (taken()), and
    the number of images that could not be downloaded and were replaced by a redraw."""
    rng = random.Random(SEED)
    free = {
        c: [i for i in pools.by_class[c] if i.split == "train" and i.image_id not in used]
        for c in B.NAMES
    }
    for v in free.values():
        rng.shuffle(v)
    negs = {
        c: [i for i in pools.by_class.get(c, []) if i.split == "train" and i.image_id not in used]
        for c in B.NEGATIVES
    }
    for v in negs.values():
        rng.shuffle(v)

    def take_neg(n: int, skip: set[str]) -> list[B.Image]:
        out: list[B.Image] = []
        queues = {c: [i for i in v if i.image_id not in skip] for c, v in negs.items()}
        while len(out) < n and any(queues.values()):
            for c in B.NEGATIVES:
                if queues[c] and len(out) < n:
                    out.append(queues[c].pop(0))
        return out

    bad: set[str] = set()
    status: dict[str, str] = {}
    for _ in range(4):
        picks = {c: [i for i in free[c] if i.image_id not in bad][:PER_CLASS] for c in B.NAMES}
        val = picks["bear"] + picks["panda"] + take_neg(NEG, bad)
        new_bad = B.fetch(val, 16, status)
        if not new_bad:
            return val, len(bad)
        bad |= new_bad
    raise SystemExit("[val] still unusable images after 4 rounds")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--draw",
        action="store_true",
        help="draw D_val anew and write its list to data/yolo_bears/ids/val.txt, in "
        "place of building the published D_val from that list",
    )
    args = p.parse_args(argv)
    images: dict[str, B.Image] = {}
    for split, name in B.CSV_FOR.items():
        images |= B.read_csv(B.CSV_DIR / name, split)
    pools = B.build_pools(images)
    val = None if args.draw else B.pinned("val", pools, images)
    replaced, missing, drawn = 0, [], val is None
    if drawn:
        val, replaced = draw(pools, taken())
    else:
        bad = B.fetch(val, 16, {})
        missing = [i.image_id for i in val if i.image_id in bad]
        val = [i for i in val if i.image_id not in bad]
        if missing:
            print(
                f"[val] WARNING: {len(missing)} published images could not be downloaded or "
                f"are rotated now, and were left out: {missing}. This is no longer the runs' "
                "D_val; the manifest lists the images."
            )
    shared = sorted({i.image_id for i in val} & B.published_ids(but="val"))
    if shared:
        raise SystemExit(
            f"[val] {len(shared)} of D_val's images are in another published set too (the "
            f"first: {shared[0]}). D_val shares no image with the other sets: nothing was built."
        )
    if drawn:
        B.write_ids("val", val)
    for im in val:
        B.write_label(im.image_id, pools.labels[im.image_id])
    out = B.write_list("val", val)
    B.write_yaml("val", B.BEARS_DIR / "dev.txt", out)
    counts = B._count(val, pools.labels)
    neg = [i for i in val if not pools.labels[i.image_id]]
    kinds = {c: sum(1 for i in neg if c in {b.name for b in i.boxes}) for c in B.NEGATIVES}
    manifest = {
        "seed": SEED,
        "counts": counts,
        "negatives_by_kind": kinds,
        "unusable_replaced": replaced,
    }
    if missing:
        manifest["missing"] = missing
    (B.BEARS_DIR / "val_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[val] {counts}; negatives by kind: {kinds}")


if __name__ == "__main__":
    main()
