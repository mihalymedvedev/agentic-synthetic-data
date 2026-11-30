"""train_detector and evaluate: the detector side of the agent's loop.

train_detector fine-tunes the base detector on the baseline's list (D_real + replay) plus the
synthetic images that passed the judge. Every run starts from the same base weights, with the same
recipe and 1000 optimizer steps (detector/yolo.py), so runs differ only in their data; the result
is the last checkpoint, nothing is selected on D_dev. evaluate gives the per-class AP on D_dev
next to the baseline of the same N and seed, and the spread of the baseline over three seeds: a
difference smaller than that is noise. D_test is not reachable from here; it is measured once, at
the end, outside the agent's tools.
"""

from __future__ import annotations

import json
import random
import uuid
from collections.abc import Callable
from pathlib import Path

from agentic_synth import db
from agentic_synth.config import RUNS_DIR
from agentic_synth.data.splits import TARGETS, YOLO_DIR
from agentic_synth.detector import yolo

ROLE = "synth"
SPLIT = "dev"
BASE_WEIGHTS = yolo.PROJECT / "base" / "weights" / "last.pt"
LISTS = RUNS_DIR / "train_lists"
MODEL_ROLES = (yolo.BASELINE_ROLE, ROLE)  # models the agent may evaluate and analyse


def synth_images(
    folder: Path, judged_only: bool = True, modes: tuple[str, ...] | None = None
) -> list[Path]:
    """Images of one generation run that pseudo_label kept and, by default, the judge passed;
    optionally only those of some generation modes (the day-7 mode comparison)."""
    kept = {
        d["image_id"]: Path(d["path"])
        for d in json.loads((folder / "labels.json").read_text())
        if d["kept"] and (modes is None or d["mode"] in modes)
    }
    if not judged_only:
        return sorted(kept.values())
    judged = folder / "judge.json"
    if not judged.exists():
        raise ValueError(f"{folder.name}: run judge_images first")
    passed = [j["image_id"] for j in json.loads(judged.read_text()) if j["passed"]]
    return sorted(kept[i] for i in passed if i in kept)


def build_list(
    name: str,
    n_shot: int,
    seed: int,
    synth: list[Path],
    synth_share: float | None,
    sample_seed: int | None = None,
    ft: str | None = None,
) -> tuple[Path, dict]:
    """Training list = the baseline's (real + replay) + synthetic images. synth_share is the
    synthetic share among the target-class images (synthetic / (synthetic + real)); None takes all
    of them. The sample is fixed by sample_seed, by default the data seed. ft: another list of the
    same real images (more replay: scripts/archive/replay_baseline.py); default ft_n<N>_s<seed>."""
    real_ft = f"ft_n{n_shot}_s{seed}"
    lines = (YOLO_DIR / f"{ft or real_ft}.txt").read_text().split()
    n_real = json.loads((YOLO_DIR / "manifest.json").read_text())["fewshot"][real_ft]["real_images"]
    chosen = sorted(synth)
    if synth_share is not None:
        k = round(synth_share * n_real / (1 - synth_share))
        random.Random(seed if sample_seed is None else sample_seed).shuffle(chosen)
        chosen = sorted(chosen[:k])
    LISTS.mkdir(parents=True, exist_ok=True)
    txt, yaml = LISTS / f"{name}.txt", LISTS / f"{name}.yaml"
    txt.write_text("\n".join(lines + [str(p) for p in chosen]) + "\n")
    dev = json.loads((YOLO_DIR / "dev.yaml").read_text())
    yaml.write_text(json.dumps(dev | {"train": str(txt)}))
    share = len(chosen) / (len(chosen) + n_real)
    return yaml, {
        "n_real": n_real,
        "n_replay": len(lines) - n_real,
        "n_synth": len(chosen),
        "synth_share": round(share, 3),
        "n_synth_available": len(synth),
    }


def model_row(con, model_id: str, roles: tuple[str, ...] | None = MODEL_ROLES) -> dict:
    """The latest run of a model; roles=None also finds the ones the agent may not use."""
    row = con.execute(
        "SELECT name, role, n_shot, seed, weights FROM det_runs WHERE name = ? "
        "ORDER BY run_id DESC LIMIT 1",
        [model_id],
    ).fetchone()
    if row is None or (roles is not None and row[1] not in roles):
        raise ValueError(f"unknown model {model_id!r}")
    return dict(zip(("name", "role", "n_shot", "seed", "weights"), row, strict=True))


def dev_ap(con, name: str, split: str = SPLIT) -> dict[str, tuple[float, float]]:
    """{class: (AP50, AP50-95)} on D_dev, from the latest evaluation of the model."""
    rows = con.execute(
        "SELECT class_name, ap50, ap50_95 FROM det_ap WHERE name = ? AND split = ? AND run_id = "
        "(SELECT max(run_id) FROM det_ap WHERE name = ? AND split = ?)",
        [name, split, name, split],
    ).fetchall()
    return {c: (a50, a) for c, a50, a in rows}


def compare(con, model_id: str, split: str = SPLIT, reference: str | None = None) -> dict:
    """AP of a model next to a reference model (default: the baseline of the same N and seed),
    and the spread of the baselines over the data seeds, all on one evaluation split."""
    m = model_row(con, model_id)
    n, seed = m["n_shot"], m["seed"]
    base_name = reference or f"{yolo.BASELINE_ROLE}_n{n}_s{seed}"
    ap, base = dev_ap(con, model_id, split), dev_ap(con, base_name, split)
    seeds = [
        dev_ap(con, r[0], split)
        for r in con.execute(
            "SELECT DISTINCT name FROM det_runs WHERE role = ? AND n_shot = ?",
            [yolo.BASELINE_ROLE, n],
        ).fetchall()
    ]
    classes = []
    for t in TARGETS:
        a50, a = ap.get(t, (0.0, 0.0))
        b = base.get(t, (0.0, 0.0))[1]
        vals = [s[t][1] for s in seeds if t in s]
        spread = max(vals) - min(vals) if vals else 0.0
        classes.append(
            {
                "class_name": t,
                "ap50_95": round(a, 4),
                "ap50": round(a50, 4),
                "baseline_ap50_95": round(b, 4),
                "delta": round(a - b, 4),
                "baseline_seed_spread": round(spread, 4),
            }
        )
    summary = yolo.summarise(ap)["base_classes_mAP"]
    base_summary = yolo.summarise(base)["base_classes_mAP"] if base else float("nan")
    return {
        "model_id": model_id,
        "split": split,
        "n_shot": n,
        "seed": seed,
        "baseline_id": base_name,
        "classes": classes,
        "base_classes_map": round(summary, 4),
        "baseline_base_classes_map": round(base_summary, 4),
    }


def evaluate(
    db_path,
    model_id: str,
    evaluator: Callable = yolo.evaluate,
    split: str = SPLIT,
    reference: str | None = None,
) -> dict:
    """AP of a trained model on an evaluation split (D_dev by default; dev_neg5000 is D_dev plus
    5000 images without a target) next to its reference; evaluates the model first if needed."""
    con = db.connect(db_path)
    try:
        m = model_row(con, model_id)
        ref = reference or f"{yolo.BASELINE_ROLE}_n{m['n_shot']}_s{m['seed']}"
        for name in dict.fromkeys([model_id, ref]):  # the model, then what it is compared with
            if not dev_ap(con, name, split):
                m = model_row(con, name)
                con.close()
                ap = evaluator(Path(m["weights"]), YOLO_DIR / f"{split}.yaml", f"{name}_{split}")
                con = db.connect(db_path)
                run_id = db.new_run(con, "det_eval", {"model": name, "split": split})
                yolo.log_eval(con, run_id, name, split, ap)
        return compare(con, model_id, split, reference)
    finally:
        con.close()


def train_detector(
    db_path,
    folders: list[Path],
    n_shot: int,
    seed: int,
    synth_share: float | None = None,
    judged_only: bool = True,
    iters: int = 1000,
    trainer: Callable = yolo.train,
    evaluator: Callable = yolo.evaluate,
    modes: tuple[str, ...] | None = None,
    tag: str | None = None,
    split: str = SPLIT,
    reference: str | None = None,
    base_folders: tuple[Path, ...] = (),
    train_seed: int = 0,
    sample_seed: int | None = None,
    ft: str | None = None,
    lr0: float | None = None,
    close_mosaic_steps: int = yolo.CLOSE_MOSAIC_STEPS,
) -> dict:
    """Fine-tune on real + replay + synthetic, evaluate on `split` next to `reference`.
    base_folders: judged runs that every training includes (the static pool, when an agent
    builds on it). train_seed: the training's own randomness (order, augmentation); the data
    seed only picks the real images. The database is only opened around the writes, not during
    the ~25 min of training."""
    if synth_share is not None and not 0 <= synth_share < 1:
        raise ValueError(f"synth_share must be in [0, 1), got {synth_share}")
    synth = sorted(
        {p for f in (*base_folders, *folders) for p in synth_images(f, judged_only, modes)}
    )
    if not synth and synth_share != 0:
        raise ValueError("no synthetic images to train on: none passed the judge")
    name = f"{ROLE}_n{n_shot}_s{seed}_{uuid.uuid4().hex[:6]}"
    yaml, counts = build_list(name, n_shot, seed, synth, synth_share, sample_seed, ft)
    n_train = counts["n_real"] + counts["n_replay"] + counts["n_synth"]
    epochs = yolo.epochs_for(n_train, iters)
    recipe = yolo.finetune_kwargs(n_train, lr0=lr0, close_mosaic_steps=close_mosaic_steps)
    cfg = (
        {
            "name": name,
            "folders": [str(f) for f in folders],
            "n_shot": n_shot,
            "seed": seed,
            "synth_share": synth_share,
            "judged_only": judged_only,
            "iters": iters,
            "epochs": epochs,
            "modes": modes,
            "tag": tag,
            "split": split,
            "reference": reference,
            "base_folders": [str(f) for f in base_folders],
            "train_seed": train_seed,
            "sample_seed": sample_seed,
            "ft": ft,
        }
        | counts
        | recipe
    )
    con = db.connect(db_path)
    run_id = db.new_run(con, "det_synth", cfg)
    con.close()
    weights, secs = trainer(
        name, yaml, epochs, start=BASE_WEIGHTS, val=False, seed=train_seed, **recipe
    )
    ap = evaluator(weights, YOLO_DIR / f"{split}.yaml", f"{name}_{split}")
    con = db.connect(db_path)
    try:
        db.insert_det_run(
            con,
            run_id,
            name,
            ROLE,
            n_shot,
            seed,
            epochs,
            n_train,
            str(BASE_WEIGHTS),
            str(weights),
            secs,
        )
        yolo.log_eval(con, run_id, name, split, ap)
        ref = reference or f"{yolo.BASELINE_ROLE}_n{n_shot}_s{seed}"
        if not dev_ap(con, ref, split):  # e.g. the first training on a new evaluation split
            con.close()
            evaluate(db_path, ref, evaluator, split)
            con = db.connect(db_path)
        extra = {"epochs": epochs, "minutes": round(secs / 60, 1), "tag": tag}
        return compare(con, name, split, reference) | counts | extra
    finally:
        con.close()
