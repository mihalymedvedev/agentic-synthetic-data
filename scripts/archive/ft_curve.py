"""Fine-tuning curve on D_dev: after how many steps does a few-shot fine-tune level off?

The baselines train with val=False, so they have no validation curve. This reruns the seed-0
fine-tunes with a longer budget, saves a checkpoint about every `--every` steps and evaluates
each one on D_dev. Never on D_test: the step budget is a choice we make, so it is made on dev.
Per checkpoint: AP50-95 of the three target classes and the base-class mAP (forgetting).

Caveat: Ultralytics decays the learning rate linearly over the whole run, so step 1000 of a
2000-step run has a higher learning rate than the end of a 1000-step run.

Usage: uv run python scripts/archive/ft_curve.py --shots 20 50 100 --iters 2000 --every 100
Resumable: a finished training run is not repeated, only evaluated.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

from agentic_synth import db
from agentic_synth.config import REPORTS_DIR
from agentic_synth.data.splits import TARGETS, YOLO_DIR
from agentic_synth.detector import yolo

BUDGET = 1000  # the baselines' step budget, marked on the plot
FIELDS = ["n", "step", *TARGETS, "targets_mean", "base_classes_mAP"]


def checkpoints(wdir: Path, epochs: int) -> dict[int, Path]:
    """{epochs completed: file}. Ultralytics names them by the 0-based epoch index."""
    out = {int(re.fullmatch(r"epoch(\d+)", p.stem)[1]) + 1: p for p in wdir.glob("epoch*.pt")}
    out[epochs] = wdir / "last.pt"
    return out


def row(n: int, step: int, ap: dict) -> dict:
    s = yolo.summarise(ap)
    return {"n": n, "step": step, **s, "targets_mean": sum(s[t] for t in TARGETS) / len(TARGETS)}


def level_off_step(points: list[tuple[int, float]], frac: float = 0.95) -> int:
    """First step whose 3-point moving average reaches `frac` of the best moving average."""
    ys = [y for _, y in points]
    ma = [sum(ys[max(0, i - 1) : i + 2]) / len(ys[max(0, i - 1) : i + 2]) for i in range(len(ys))]
    best = max(ma)
    return next(s for (s, _), m in zip(points, ma, strict=True) if m >= frac * best)


def plot(rows: list[dict], path: Path, base_map: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    colors = dict(zip(TARGETS, ["#2a78d6", "#eb6834", "#1baf7a"], strict=True))  # slots 1-3
    shots = sorted({r["n"] for r in rows})
    fig, axes = plt.subplots(
        2, len(shots), figsize=(4.2 * len(shots), 6.4), sharex=True, sharey="row", facecolor=surface
    )
    for j, n in enumerate(shots):
        rs = sorted((r for r in rows if r["n"] == n), key=lambda r: r["step"])
        steps = [r["step"] for r in rs]
        top, bottom = axes[0][j], axes[1][j]
        for t in TARGETS:
            ys = [r[t] for r in rs]
            top.plot(steps, ys, color=colors[t], lw=2, solid_capstyle="round")
            top.plot(steps[-1], ys[-1], "o", ms=8, color=colors[t], mec=surface, mew=2)
            if j == len(shots) - 1:
                top.annotate(
                    t,
                    (steps[-1], ys[-1]),
                    xytext=(8, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                    color=ink2,
                )
        bm = [r["base_classes_mAP"] for r in rs]
        bottom.plot(steps, bm, color="#6250d6", lw=2, solid_capstyle="round")
        bottom.axhline(base_map, color=ink2, lw=1)
        if j == 0:
            bottom.annotate(
                "before fine-tuning",
                (steps[-1], base_map),
                xytext=(0, 4),
                textcoords="offset points",
                ha="right",
                fontsize=8,
                color=ink2,
            )
        top.set_title(f"N = {n} images per class", fontsize=10, color=ink, loc="left")
        for ax in (top, bottom):
            ax.set_facecolor(surface)
            ax.grid(axis="y", color=grid, lw=1)
            ax.axvline(BUDGET, color=ink2, lw=1, ls=(0, (2, 2)))
            ax.tick_params(colors=ink2, labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(grid)
        bottom.set_xlabel("optimizer steps (batch 32)", fontsize=9, color=ink2)
    axes[0][0].set_ylabel("target AP50-95 on D_dev", fontsize=9, color=ink2)
    axes[1][0].set_ylabel("base-class mAP50-95 on D_dev", fontsize=9, color=ink2)
    axes[0][0].annotate(
        f"{BUDGET} steps (baselines)",
        (BUDGET, 0),
        xycoords=("data", "axes fraction"),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=8,
        color=ink2,
    )
    handles = [plt.Line2D([], [], color=colors[t], lw=2) for t in TARGETS]
    fig.legend(
        handles,
        TARGETS,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=9,
        labelcolor=ink2,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout(rect=(0, 0, 0.94, 0.95))
    fig.savefig(path, dpi=150, facecolor=surface)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--shots", type=int, nargs="+", default=[20, 50, 100])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--every", type=int, default=100, help="steps between checkpoints")
    p.add_argument("--base", type=Path, default=yolo.PROJECT / "base" / "weights" / "last.pt")
    p.add_argument("--optimizer", default="auto", help="auto = the baselines' AdamW 1.2e-4")
    p.add_argument("--lr0", type=float, default=None, help="only with an explicit optimizer")
    p.add_argument(
        "--warmup-bias-lr",
        type=float,
        default=None,
        help="explicit optimizers keep Ultralytics 0.1 (auto sets 0); 0 avoids a bias shock",
    )
    p.add_argument("--tag", default="", help="suffix for run names and report files")
    args = p.parse_args()

    dev = YOLO_DIR / "dev.yaml"
    con = db.connect()
    out_csv = REPORTS_DIR / f"ft_curve{args.tag}.csv"
    opt = {"optimizer": args.optimizer} | ({"lr0": args.lr0} if args.lr0 is not None else {})
    if args.warmup_bias_lr is not None:
        opt["warmup_bias_lr"] = args.warmup_bias_lr
    base_row = row(0, 0, yolo.evaluate(args.base, dev, "curve_base_dev"))
    rows: list[dict] = []
    for n in args.shots:
        name = f"curve_n{n}_s{args.seed}_{args.iters}{args.tag}"
        n_train = sum(1 for _ in (YOLO_DIR / f"ft_n{n}_s{args.seed}.txt").open())
        per_epoch = math.ceil(n_train / yolo.COMMON["batch"])
        epochs = yolo.epochs_for(n_train, args.iters)
        wdir = yolo.PROJECT / name / "weights"
        run_id = db.new_run(con, "det_curve", vars(args) | {"n": n, "base": str(args.base)})
        if not (wdir / "last.pt").exists():
            weights, secs = yolo.train(
                name,
                YOLO_DIR / f"ft_n{n}_s{args.seed}.yaml",
                epochs,
                start=args.base,
                val=False,
                save_period=max(1, round(args.every / per_epoch)),
                **opt,
            )
            db.insert_det_run(
                con,
                run_id,
                name,
                "curve",
                n,
                args.seed,
                epochs,
                n_train,
                str(args.base),
                str(weights),
                secs,
            )
            print(f"[curve] {name}: {epochs} epochs in {secs / 60:.1f} min", flush=True)
        rows.append(base_row | {"n": n})
        for ep, ckpt in sorted(checkpoints(wdir, epochs).items()):
            ap = yolo.evaluate(ckpt, dev, f"{name}_e{ep}")
            yolo.log_eval(con, run_id, f"{name}@{ep * per_epoch}", "dev", ap)
            rows.append(row(n, ep * per_epoch, ap))
            r = rows[-1]
            print(
                f"[curve] N={n} step {r['step']}: targets {r['targets_mean']:.3f}, "
                f"base {r['base_classes_mAP']:.3f}",
                flush=True,
            )
        with out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)

    lines = [
        "| N | Levels off at (95 % of best) | Best target mean | at step | Target mean at "
        f"{BUDGET} | Base mAP at {BUDGET} | Base mAP at the end |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in args.shots:
        rs = sorted((r for r in rows if r["n"] == n and r["step"] > 0), key=lambda r: r["step"])
        pts = [(r["step"], r["targets_mean"]) for r in rs]
        best = max(rs, key=lambda r: r["targets_mean"])
        near = min(rs, key=lambda r: abs(r["step"] - BUDGET))
        lines.append(
            f"| {n} | {level_off_step(pts)} | {best['targets_mean']:.3f} | {best['step']} "
            f"| {near['targets_mean']:.3f} | {near['base_classes_mAP']:.3f} "
            f"| {rs[-1]['base_classes_mAP']:.3f} |"
        )
    note = (
        f"Seed {args.seed}, {args.iters} steps, optimizer {args.optimizer} lr0 {args.lr0}, "
        f"warmup bias lr {args.warmup_bias_lr if args.warmup_bias_lr is not None else 'default'}, "
        f"checkpoint every ~{args.every} steps, all on "
        f"D_dev. Base-class mAP before fine-tuning: {base_row['base_classes_mAP']:.3f}.\n\n"
    )
    (REPORTS_DIR / f"ft_curve{args.tag}.md").write_text(note + "\n".join(lines) + "\n")
    plot(rows, REPORTS_DIR / f"ft_curve{args.tag}.png", base_row["base_classes_mAP"])
    print(note + "\n".join(lines))


if __name__ == "__main__":
    main()
