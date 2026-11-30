"""YOLO26n on config.DEVICE (MPS on a Mac, where every run was made): training and per-class
evaluation, every run logged to DuckDB.

The base detector starts from ImageNet classification weights (yolo26n-cls), never from the
COCO-trained detection weights, which have already seen the target classes.

Usage:
  uv run asd-train-base --epochs 30
  uv run asd-baseline --shots 20 50 100 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from agentic_synth import config, db
from agentic_synth.config import MODELS_DIR, RUNS_DIR
from agentic_synth.data.splits import TARGETS, YOLO_DIR

PROJECT = RUNS_DIR / "yolo"
MODEL_CFG = "yolo26n.yaml"
CLS_WEIGHTS = MODELS_DIR / "yolo26n-cls.pt"
COMMON = {
    "imgsz": 640,
    "batch": 32,
    "workers": 8,
    "plots": False,
    "verbose": False,
}


def common() -> dict:
    """What every training and validation call gets: COMMON and the device. The device is read
    here, when a model is about to run, and not at this module's import (config.DEVICE)."""
    return COMMON | {"device": config.DEVICE}


# Fine-tuning recipe from 2026-11-11, chosen on D_dev (scripts/archive/ft_curve.py,
# reports/ft_curve*.md). Ultralytics' "auto" picked AdamW 1.2e-4 for 80 classes, which had not
# levelled off after 1000 steps; 1e-3 levels off after about 300-550. An explicit optimizer keeps
# warmup_bias_lr = 0.1, a 100x step for the biases at the start, so it is set to 0 as "auto" does.
FT_RECIPE = {"optimizer": "AdamW", "lr0": 1e-3, "warmup_bias_lr": 0.0}
CLOSE_MOSAIC_STEPS = 100  # the last ~100 steps without mosaic, whatever the training-set size
BASELINE_ROLE = "baseline_r2"  # role "baseline" holds the runs with the old "auto" recipe


def train(
    name: str, data: Path, epochs: int, start: Path | None = None, seed: int = 0, **kw
) -> tuple[Path, float]:
    """Train; return (last.pt, seconds). Fixed epochs and last.pt, so no selection on val. seed:
    the training's randomness (batch order, augmentation), deterministic for a given seed."""
    from ultralytics import YOLO

    if start is None:
        from ultralytics.utils.downloads import attempt_download_asset

        model = YOLO(MODEL_CFG)
        kw["pretrained"] = attempt_download_asset(str(CLS_WEIGHTS))
    else:
        model = YOLO(str(start))
    t0 = time.time()
    model.train(
        data=str(data),
        epochs=epochs,
        project=str(PROJECT),
        name=name,
        exist_ok=True,
        seed=seed,
        deterministic=True,
        **common(),
        **kw,
    )
    return PROJECT / name / "weights" / "last.pt", time.time() - t0


def per_class_ap(all_ap, class_index, names: dict[int, str]) -> dict[str, tuple[float, float]]:
    """{class name: (AP50, AP50-95)} from Ultralytics' all_ap (classes x 10 IoU thresholds)."""
    out = {}
    for row, c in zip(all_ap, class_index, strict=True):
        out[names[int(c)]] = (float(row[0]), float(sum(row) / len(row)))
    return out


def evaluate(weights: Path, data: Path, tag: str) -> dict[str, tuple[float, float]]:
    from ultralytics import YOLO

    r = YOLO(str(weights)).val(
        data=str(data), project=str(PROJECT / "val"), name=tag, exist_ok=True, **common()
    )
    return per_class_ap(r.box.all_ap, r.box.ap_class_index, r.names)


def summarise(ap: dict[str, tuple[float, float]]) -> dict[str, float]:
    """Target-class AP50-95, plus the mean over the base classes present."""
    out = {t: ap.get(t, (0.0, 0.0))[1] for t in TARGETS}
    base = [v[1] for k, v in ap.items() if k not in TARGETS]
    out["base_classes_mAP"] = sum(base) / len(base) if base else float("nan")
    return out


def log_eval(con, run_id: str, name: str, split: str, ap: dict[str, tuple[float, float]]) -> None:
    for cls_name, (ap50, ap5095) in ap.items():
        db.insert_det_ap(con, run_id, name, split, cls_name, ap50, ap5095)


def _print(name: str, split: str, ap: dict[str, tuple[float, float]]) -> None:
    s = summarise(ap)
    cells = ", ".join(f"{k} {v:.3f}" for k, v in s.items())
    print(f"[yolo] {name} on {split}: AP50-95 {cells}", flush=True)


def train_base_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Base detector: COCO train images without targets.")
    p.add_argument("--epochs", type=int, default=30)
    args = p.parse_args(argv)
    con = db.connect()
    run_id = db.new_run(con, "det_base", vars(args))
    n_train = sum(1 for _ in (YOLO_DIR / "base_train.txt").open())
    # From-scratch head: SGD as in Ultralytics' COCO recipe. "auto" would pick AdamW with a
    # fine-tuning learning rate (1.2e-4) because the run has fewer than 10k iterations.
    weights, secs = train("base", YOLO_DIR / "base.yaml", args.epochs, optimizer="SGD", lr0=0.01)
    db.insert_det_run(
        con,
        run_id,
        "base",
        "base",
        None,
        None,
        args.epochs,
        n_train,
        "yolo26n-cls (ImageNet)",
        str(weights),
        secs,
    )
    for split, yaml in [("base_val", YOLO_DIR / "base.yaml"), ("test", YOLO_DIR / "test.yaml")]:
        ap = evaluate(weights, yaml, f"base_{split}")
        log_eval(con, run_id, "base", split, ap)
        _print("base", split, ap)
    print(f"[yolo] base: {secs / 3600:.1f} h, weights {weights}")


def epochs_for(n_images: int, iters: int, batch: int = COMMON["batch"]) -> int:
    """Epochs that give about `iters` optimizer steps, so every fine-tune gets the same compute."""
    return max(10, round(iters / math.ceil(n_images / batch)))


def finetune_kwargs(
    n_images: int,
    batch: int = COMMON["batch"],
    lr0: float | None = None,
    close_mosaic_steps: int = CLOSE_MOSAIC_STEPS,
) -> dict:
    """The fine-tuning recipe, with mosaic switched off for a fixed number of steps. lr0 and
    close_mosaic_steps override it (scripts/recipe_transfer.py tries the bear/panda agent's)."""
    per_epoch = math.ceil(n_images / batch)
    out = FT_RECIPE | {"close_mosaic": max(1, round(close_mosaic_steps / per_epoch))}
    return out if lr0 is None else out | {"lr0": lr0}


def baseline_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Baseline: base detector fine-tuned on N real images.")
    p.add_argument("--shots", type=int, nargs="+", default=[20, 50, 100])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--iters", type=int, default=1000, help="optimizer steps per fine-tune")
    p.add_argument("--base", type=Path, default=PROJECT / "base" / "weights" / "last.pt")
    args = p.parse_args(argv)
    con = db.connect()
    # Resumable: a run with test results is done; a run cut off before that starts again clean.
    done = {
        r[0]
        for r in con.execute("SELECT DISTINCT name FROM det_ap WHERE split = 'test'").fetchall()
    }
    for seed in args.seeds:
        for n in args.shots:
            name = f"{BASELINE_ROLE}_n{n}_s{seed}"
            if name in done:
                print(f"[yolo] {name}: done, skipped", flush=True)
                continue
            con.execute("DELETE FROM det_ap WHERE name = ?", [name])
            con.execute("DELETE FROM det_runs WHERE name = ?", [name])
            data = YOLO_DIR / f"ft_n{n}_s{seed}.yaml"
            n_train = sum(1 for _ in (YOLO_DIR / f"ft_n{n}_s{seed}.txt").open())
            epochs = epochs_for(n_train, args.iters)
            recipe = finetune_kwargs(n_train)
            cfg = vars(args) | {"n": n, "seed": seed, "base": str(args.base), "epochs": epochs}
            run_id = db.new_run(con, "det_baseline", cfg | recipe)
            weights, secs = train(name, data, epochs, start=args.base, val=False, **recipe)
            db.insert_det_run(
                con,
                run_id,
                name,
                BASELINE_ROLE,
                n,
                seed,
                epochs,
                n_train,
                str(args.base),
                str(weights),
                secs,
            )
            for split, yaml in [("dev", YOLO_DIR / "dev.yaml"), ("test", YOLO_DIR / "test.yaml")]:
                ap = evaluate(weights, yaml, f"{name}_{split}")
                log_eval(con, run_id, name, split, ap)
                _print(name, split, ap)
            print(f"[yolo] {name}: {epochs} epochs in {secs / 60:.1f} min", flush=True)
