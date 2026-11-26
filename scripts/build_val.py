"""D_val for Experiment B: a second dev split, for deciding, not for looking.

The data agent looks at D_dev's failures, so D_dev scores favour image sets aimed at D_dev's own
photos. In the round-based runs the agent decides whether a round helped on D_val instead: it
gets D_val's numbers, never its images.

D_val comes from Open Images train images that no other set uses: not D_test, not D_dev, not
the real images or negatives of any data seed. 90 bears, 90 pandas (nearly all the free ones)
and 200 images without either, round-robin over the look-alike kinds, hardest first.

Usage: uv run python scripts/build_val.py   -> data/yolo_bears/val.txt, val.yaml
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor

from agentic_synth.data import bears as B

PER_CLASS = 90
NEG = 200
SEED = 77


def main() -> None:
    images: dict[str, B.Image] = {}
    for split, name in B.CSV_FOR.items():
        images |= B.read_csv(B.CSV_DIR / name, split)
    pools = B.build_pools(images)
    sets = B.make_sets(pools)
    sets |= B.real_sets(sets)
    used = {i.image_id for k, v in sets.items() if not k.startswith("pool_") for i in v}
    rng = random.Random(SEED)
    free = {c: [i for i in sets[f"pool_{c}"] if i.image_id not in used] for c in B.NAMES}
    for v in free.values():
        rng.shuffle(v)
    negs = {c: [i for i in pools.by_class.get(c, []) if i.split == "train" and
                i.image_id not in used] for c in B.NEGATIVES}  # fmt: skip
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
    for _ in range(4):
        picks = {c: [i for i in free[c] if i.image_id not in bad][:PER_CLASS] for c in B.NAMES}
        neg = take_neg(NEG, bad)
        val = picks["bear"] + picks["panda"] + neg
        with ThreadPoolExecutor(16) as ex:
            status = dict(zip([i.image_id for i in val], ex.map(B.download, val), strict=True))
        new_bad = {k for k, st in status.items() if st in ("failed", "rotated")}
        print(f"[val] {len(val)} images, {len(new_bad)} unusable", flush=True)
        if not new_bad:
            break
        bad |= new_bad
    else:
        raise SystemExit("[val] still unusable images after 4 rounds")
    for im in val:
        B.write_label(im.image_id, pools.labels[im.image_id])
    out = B.write_list("val", val)
    B.write_yaml("val", B.BEARS_DIR / "dev.txt", out)
    counts = B._count(val, pools.labels)
    kinds = {c: sum(1 for i in neg if c in {b.name for b in i.boxes}) for c in B.NEGATIVES}
    (B.BEARS_DIR / "val_manifest.json").write_text(json.dumps(
        {"seed": SEED, "counts": counts, "negatives_by_kind": kinds,
         "unusable_replaced": len(bad)}, indent=1))  # fmt: skip
    print(f"[val] {counts}; negatives by kind: {kinds}")


if __name__ == "__main__":
    main()
