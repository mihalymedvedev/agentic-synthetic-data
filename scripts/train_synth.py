"""Fine-tune on real + replay + judged synthetic images and compare with the baseline on D_dev.

The same as the train_detector MCP tool, for runs outside the agent (day 5 smoke run, day 7
ablations).
Usage: uv run python scripts/train_synth.py runs/gen/judge_pool --n 20 --seed 0 [--share 0.3]
         [--unjudged] [--modes free layout] [--tag share_0.3] [--train-seed 1]
         [--sample-seed 1] [--ft ft_n20_s0_rp6 --reference baseline_rp6_n20_s0]
         [--lr0 0.0008 --close-mosaic-steps 500]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_synth.config import DB_PATH
from agentic_synth.detector import yolo
from agentic_synth.tools import train as tr


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--share", type=float, default=None, help="synthetic share; default: all")
    p.add_argument("--unjudged", action="store_true", help="every kept image, judge ignored")
    p.add_argument("--modes", nargs="+", default=None, help="only these generation modes")
    p.add_argument("--tag", default=None, help="a name for the run in reports (runs.config)")
    p.add_argument("--train-seed", type=int, default=0, help="the training's own randomness")
    p.add_argument(
        "--sample-seed",
        type=int,
        default=None,
        help="which images --share samples (default: the data seed)",
    )
    p.add_argument("--ft", default=None, help="real + replay list (default ft_n<N>_s<seed>)")
    p.add_argument("--reference", default=None, help="compare with this model, not the baseline")
    p.add_argument("--lr0", type=float, default=None, help="override the recipe's learning rate")
    p.add_argument("--close-mosaic-steps", type=int, default=yolo.CLOSE_MOSAIC_STEPS,
                   help="optimizer steps at the end without mosaic")  # fmt: skip
    args = p.parse_args()
    res = tr.train_detector(DB_PATH, args.folders, args.n, args.seed, args.share,
                            judged_only=not args.unjudged, tag=args.tag,
                            train_seed=args.train_seed, sample_seed=args.sample_seed,
                            modes=tuple(args.modes) if args.modes else None, ft=args.ft,
                            reference=args.reference, lr0=args.lr0,
                            close_mosaic_steps=args.close_mosaic_steps)  # fmt: skip
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
