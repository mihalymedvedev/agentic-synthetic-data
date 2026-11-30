"""Forgetting: a baseline with more replay images, the same 60 real images and 1000 steps.

Fine-tuning on 60 real images plus 120 replay images (base_train images, replay factor 2) drops the
base detector's AP on the 77 other classes from 18.1 to about 6, and its most confident false
alarms on D_test are other objects called a target. This writes a list with replay factor F
(F x 60 replay images, a superset of the factor-2 set: the same seeded order from splits.py),
data/yolo/ft_n20_s0_rp<F>.txt, trains the baseline on it (role baseline_rp, so the agent's tools
and the baseline seed spread ignore it) and evaluates it on D_dev, D_dev + 5000 negatives, D_test
and D_test2. A synthetic run on top: scripts/train_synth.py ... --ft ft_n20_s0_rp<F>
--reference baseline_rp<F>_n20_s0.

Usage: uv run python scripts/archive/replay_baseline.py --factor 6
"""

from __future__ import annotations

import argparse
import json

from agentic_synth import db
from agentic_synth.config import DB_PATH
from agentic_synth.data.coco import load_instances
from agentic_synth.data.splits import YOLO_DIR, Index, make_splits, write_dataset_yaml, write_list
from agentic_synth.detector import yolo

ROLE = "baseline_rp"
BASE_SIZE = 10000  # as built: asd-build-data --base-size 10000


def build(factor: int, n: int, seed: int) -> str:
    """Write ft_n<N>_s<seed>_rp<F>; check it extends the factor-2 list that every run used."""
    name = f"ft_n{n}_s{seed}_rp{factor}"
    if (YOLO_DIR / f"{name}.yaml").exists():
        return name
    train = Index.from_coco(load_instances("train2017"))
    s = make_splits(train, BASE_SIZE, (n,), (seed,), replay_factor=factor)
    real, replay = s.real[(n, seed)], s.replay[(n, seed)]
    file = {i: train.images[i]["file_name"] for i in set(real) | set(replay)}
    old = {
        line.rsplit("/", 1)[1] for line in (YOLO_DIR / f"ft_n{n}_s{seed}.txt").read_text().split()
    }
    if not old <= set(file.values()):
        raise SystemExit(f"{name} does not contain ft_n{n}_s{seed}: the order differs")
    lst = write_list(train, sorted(set(real) | set(replay)), "train2017", name)
    dev = json.loads((YOLO_DIR / "dev.yaml").read_text())
    write_dataset_yaml(
        name, lst, YOLO_DIR / "dev.txt", [dev["names"][str(k)] for k in range(len(dev["names"]))]
    )
    print(f"[replay] {name}: {len(real)} real + {len(replay)} replay", flush=True)
    return name


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--factor", type=int, required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=1000)
    args = p.parse_args()
    ft = build(args.factor, args.n, args.seed)
    name = f"{ROLE}{args.factor}_n{args.n}_s{args.seed}"
    con = db.connect(DB_PATH)
    try:
        done = con.execute("SELECT count(*) FROM det_runs WHERE name = ?", [name]).fetchone()[0]
    finally:
        con.close()
    if not done:
        n_train = sum(1 for _ in (YOLO_DIR / f"{ft}.txt").open())
        epochs, recipe = yolo.epochs_for(n_train, args.iters), yolo.finetune_kwargs(n_train)
        con = db.connect(DB_PATH)
        cfg = {
            "name": name,
            "ft": ft,
            "n": args.n,
            "seed": args.seed,
            "factor": args.factor,
            "epochs": epochs,
        } | recipe
        run_id = db.new_run(con, "det_baseline_rp", cfg)
        con.close()
        base = yolo.PROJECT / "base" / "weights" / "last.pt"
        weights, secs = yolo.train(
            name, YOLO_DIR / f"{ft}.yaml", epochs, start=base, val=False, **recipe
        )
        con = db.connect(DB_PATH)
        try:
            db.insert_det_run(
                con,
                run_id,
                name,
                ROLE,
                args.n,
                args.seed,
                epochs,
                n_train,
                str(base),
                str(weights),
                secs,
            )
        finally:
            con.close()
        print(f"[replay] {name}: {epochs} epochs in {secs / 60:.1f} min", flush=True)
    print(json.dumps({"model_id": name}))


if __name__ == "__main__":
    main()
