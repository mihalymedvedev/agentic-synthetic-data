"""Experiment B, end to end: a 2-class (bear, panda) detector from the base detector.

Steps (each resumable, `all` runs them in order):
  gen    200 layout images per class (FLUX 3 Klein), boxes from a generic prior, since the
         synthetic-only arm has no real example to copy. The same set S goes into every arm.
  label  OWLv2 finds the animal in each image; the detected box is the label (day-0 finding).
         An image is kept if a detection overlaps the requested box (IoU >= 0.3).
  train  5 arms, seed 0, same optimizer steps: real N = 10 / 50, S only, N = 10 / 50 + S.
         Every arm also gets the same 200 real negative images (look-alikes, no bear or panda).
  report AP per class on D_dev and D_test, bear<->panda confusion, false alarms on negatives,
         and the base detector's own COCO "bear" output as a reference.

Usage: uv run python scripts/bears_run.py all
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from agentic_synth import config, db
from agentic_synth.boxes import iou, nms_one
from agentic_synth.config import REPORTS_DIR, RUNS_DIR
from agentic_synth.data.bears import BEARS_DIR, NAMES
from agentic_synth.detector.bears_eval import CONF, MATCH_IOU, confusion
from agentic_synth.detector.yolo import PROJECT, epochs_for, evaluate, train
from agentic_synth.tools import generate as gen
from agentic_synth.tools.prompts import LOOKALIKES

N_PER_CLASS = 200
GEN_OUT = RUNS_DIR / "gen" / "bears"
SYN_DIR = BEARS_DIR.parent / "synth_bears"
OWL_QUERY = {"bear": "bear", "panda": "giant panda"}
KEEP_IOU = 0.3
EXTRA_SCORE = 0.3  # further instances in the same image
NMS_IOU = 0.5
BASE = PROJECT / "base" / "weights" / "last.pt"
ITERS = 1000
SEED = 0
TRAIN_SEED = 0  # train: the training's own seed (--train-seed); every stored arm used 0
ARMS = {  # name: (real N or None, synthetic lists in data/yolo_bears)
    "real10": (10, ()),
    "real50": (50, ()),
    "synth": (None, ("synth",)),
    "real10_synth": (10, ("synth",)),
    "real50_synth": (50, ("synth",)),
    # night 5: S plus generated hard negatives, or plus as many more bear/panda images (control)
    "real10_neg": (10, ("synth", "synth_neg")),
    "real50_neg": (50, ("synth", "synth_neg")),
    "real10_pos": (10, ("synth", "synth_pos")),
    "real50_pos": (50, ("synth", "synth_pos")),
}
FIRST_ARMS = ("real10", "real50", "synth", "real10_synth", "real50_synth")  # the day-3 report
# night 5: hard negatives and a control set, both free mode (Z-Image-Turbo), the bears' scenes
GEN2_OUT = RUNS_DIR / "gen" / "bears2"
SYN2_DIR = BEARS_DIR.parent / "synth_bears2"
N_NEG = 20  # per look-alike, 7 kinds
N_POS = 75  # per class; the control keeps as many images as the negatives that pass
GEN2_SEED = 2
POS_MIN = 0.3  # a control image needs its animal found at least this sure
NEG_DROP = 0.3  # a negative is dropped if any box is called bear or giant panda this sure
NEG_SEEN = 0.2  # and kept only if its own animal is found
# OWLv2 calls a red panda "giant panda" (0.8 against 0.4 for "red panda"), so for red pandas only
# a box it calls "bear" drops the image; the kept ones are on a contact sheet for a look by eye
NEG_IGNORE = {"red panda": {1}}
NEW_ARMS = ("real10_synth", "real10_neg", "real10_pos", "real50_synth", "real50_neg", "real50_pos")


def requests() -> list[gen.GenRequest]:
    priors = gen.generic_priors(500, seed=0)
    return [r for c in NAMES for r in gen.plan_requests(c, "layout", N_PER_CLASS, priors=priors)]


def step_gen() -> None:
    con = db.connect()
    run_id = db.new_run(con, "gen_bears", {"n_per_class": N_PER_CLASS, "mode": "layout"})
    t0 = time.time()
    res = gen.generate_images(requests(), GEN_OUT, gen.MfluxBackend(), con, run_id)
    gen.contact_sheet(res[:: max(1, len(res) // 24)][:24], GEN_OUT / "contact_sheet.jpg")
    print(f"[bears] gen: {len(res)} images in {(time.time() - t0) / 3600:.1f} h", flush=True)


def requests2() -> tuple[list[gen.GenRequest], list[gen.GenRequest]]:
    """(negatives, control): look-alikes and more bears and pandas, free mode, the bears' scenes."""
    priors = gen.generic_priors(500, seed=0)
    neg = [
        r
        for c in LOOKALIKES
        for r in gen.plan_requests(c, "free", N_NEG, seed=GEN2_SEED, priors=priors)
    ]
    pos = [
        r for c in NAMES for r in gen.plan_requests(c, "free", N_POS, seed=GEN2_SEED, priors=priors)
    ]
    return neg, pos


def step_gen2() -> None:
    neg, pos = requests2()
    con = db.connect()
    cfg = {
        "n_neg": N_NEG,
        "n_pos": N_POS,
        "mode": "free",
        "seed": GEN2_SEED,
        "lookalikes": LOOKALIKES,
    }
    run_id = db.new_run(con, "gen_bears2", cfg)
    t0 = time.time()
    res = gen.generate_images(neg + pos, GEN2_OUT, gen.MfluxBackend(), con, run_id)
    con.close()
    gen.contact_sheet(res[:: max(1, len(res) // 28)][:28], GEN2_OUT / "contact_sheet.jpg", cols=7)
    print(f"[bears] gen2: {len(res)} images in {(time.time() - t0) / 3600:.1f} h", flush=True)


def sheet(paths: list[Path], out: Path, tile: int = 200, cols: int = 10) -> None:
    """A plain grid of images with their file names, for a check by eye."""
    import math

    from PIL import Image, ImageDraw

    rows = max(1, math.ceil(len(paths) / cols))
    img = Image.new("RGB", (cols * tile, rows * tile), (24, 24, 24))
    draw = ImageDraw.Draw(img)
    for k, path in enumerate(paths):
        im = Image.open(path).convert("RGB")
        im.thumbnail((tile - 4, tile - 18))
        x, y = (k % cols) * tile, (k // cols) * tile
        img.paste(im, (x + 2, y + 2))
        draw.text((x + 3, y + tile - 15), path.stem[:30], fill=(230, 230, 230))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, quality=85)


def _link(png: Path, lines: list[str]) -> str:
    (SYN2_DIR / "images").mkdir(parents=True, exist_ok=True)
    (SYN2_DIR / "labels").mkdir(parents=True, exist_ok=True)
    link = SYN2_DIR / "images" / png.name
    if not link.exists():
        link.symlink_to(png)
    (SYN2_DIR / "labels" / f"{png.stem}.txt").write_text("".join(f"{x}\n" for x in lines))
    return str(link)


def step_label2() -> None:
    """Negatives: no box, kept only if OWLv2 finds their own animal and calls nothing a bear or
    giant panda. Control: labelled like S (OWLv2 box), then a seeded sample of as many images as
    the negatives that passed, half per class."""
    import random

    from PIL import Image

    from agentic_synth.models.owlv2 import Owlv2

    neg, pos = requests2()
    owl = Owlv2()
    stats: dict = {"neg": {}, "pos": {}}
    neg_kept, pos_kept, dropped = [], {c: [] for c in NAMES}, []
    for r in neg:
        png = GEN2_OUT / f"{r.image_id}.png"
        if not png.exists():
            continue
        st = stats["neg"].setdefault(r.class_name, {"kept": 0, "bear_or_panda": 0, "not_found": 0})
        hits = owl.detect_many(png, ["bear", "giant panda", r.class_name], threshold=0.1)
        ignore = NEG_IGNORE.get(r.class_name, set())
        if any(i < 2 and i not in ignore and sc >= NEG_DROP for sc, i, _ in hits):
            st["bear_or_panda"] += 1
            dropped.append(png)
        elif not any(i == 2 and sc >= NEG_SEEN for sc, i, _ in hits) and not ignore:
            st["not_found"] += 1
            dropped.append(png)
        else:
            st["kept"] += 1
            neg_kept.append(_link(png, []))
    for r in pos:
        png = GEN2_OUT / f"{r.image_id}.png"
        if not png.exists():
            continue
        st = stats["pos"].setdefault(r.class_name, {"kept": 0, "not_found": 0})
        hits = nms_one(owl.detect(png, OWL_QUERY[r.class_name], threshold=0.1), NMS_IOU)
        if not hits or hits[0][0] < POS_MIN:
            st["not_found"] += 1
            continue
        st["kept"] += 1
        w, h = Image.open(png).size
        cls = NAMES.index(r.class_name)
        lines = []
        for sc, (x0, y0, x1, y1) in hits:
            if sc < EXTRA_SCORE:
                break
            x0, x1 = max(0.0, x0) / w, min(w, x1) / w
            y0, y1 = max(0.0, y0) / h, min(h, y1) / h
            lines.append(
                f"{cls} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}"
            )
        pos_kept[r.class_name].append((png, lines))
    owl.close()
    rng = random.Random(0)
    control = []
    for k, c in enumerate(NAMES):
        want = len(neg_kept) // 2 + (k < len(neg_kept) % 2)
        pool = pos_kept[c]
        rng.shuffle(pool)
        control += [_link(png, lines) for png, lines in pool[:want]]
    sheet([Path(x) for x in neg_kept], SYN2_DIR / "negatives_kept.jpg")
    sheet(dropped, SYN2_DIR / "negatives_dropped.jpg")
    stats["control_images"] = len(control)
    stats["negative_images"] = len(neg_kept)
    (BEARS_DIR / "synth_neg.txt").write_text("\n".join(neg_kept) + "\n")
    (BEARS_DIR / "synth_pos.txt").write_text("\n".join(control) + "\n")
    (SYN2_DIR / "label_stats.json").write_text(json.dumps(stats, indent=2))
    print(
        f"[bears] label2: {len(neg_kept)} negatives, {len(control)} control images; "
        + json.dumps(stats),
        flush=True,
    )


def step_label() -> None:
    from PIL import Image

    from agentic_synth.models.owlv2 import Owlv2

    (SYN_DIR / "images").mkdir(parents=True, exist_ok=True)
    (SYN_DIR / "labels").mkdir(parents=True, exist_ok=True)
    owl = Owlv2()
    kept, stats = [], {"kept": 0, "no_match": 0, "extra_instances": 0}
    for r in requests():
        png = GEN_OUT / f"{r.image_id}.png"
        if not png.exists():
            continue
        hits = nms_one(owl.detect(png, OWL_QUERY[r.class_name], threshold=0.1), NMS_IOU)
        main = [h for h in hits if iou(h[1], r.box) >= KEEP_IOU]
        if not main:
            stats["no_match"] += 1
            continue
        best = max(main, key=lambda h: h[0])
        boxes = [best[1]] + [b for s, b in hits if s >= EXTRA_SCORE and b is not best[1]]
        stats["extra_instances"] += len(boxes) - 1
        w, h = Image.open(png).size
        cls = NAMES.index(r.class_name)
        lines = []
        for x0, y0, x1, y1 in boxes:
            x0, x1 = max(0.0, x0) / w, min(w, x1) / w
            y0, y1 = max(0.0, y0) / h, min(h, y1) / h
            lines.append(
                f"{cls} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}"
            )
        link = SYN_DIR / "images" / png.name
        if not link.exists():
            link.symlink_to(png)
        (SYN_DIR / "labels" / f"{r.image_id}.txt").write_text("\n".join(lines) + "\n")
        kept.append(str(link))
        stats["kept"] += 1
    owl.close()
    (BEARS_DIR / "synth.txt").write_text("\n".join(kept) + "\n")
    (SYN_DIR / "label_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[bears] label: {stats}", flush=True)


def arm_list(arm: str) -> Path:
    n, synth = ARMS[arm]
    lines = (BEARS_DIR / f"neg_s{SEED}.txt").read_text().split()
    if n:
        real = (BEARS_DIR / f"ft_real_n{n}_s{SEED}.txt").read_text().split()
        lines = list(dict.fromkeys(real + lines))  # the ft list already holds the negatives
    for lst in synth:
        lines += (BEARS_DIR / f"{lst}.txt").read_text().split()
    out = BEARS_DIR / f"arm_{arm}_s{SEED}.txt"
    out.write_text("\n".join(lines) + "\n")
    yaml = BEARS_DIR / f"arm_{arm}_s{SEED}.yaml"
    yaml.write_text(
        json.dumps(
            {"train": str(out), "val": str(BEARS_DIR / "dev.txt"), "names": dict(enumerate(NAMES))}
        )
    )
    return yaml


def step_train(arms: tuple[str, ...] = FIRST_ARMS) -> None:
    con = db.connect()
    for arm in arms:
        # another training seed gets a name of its own, which the reports' globs leave out
        name = f"bears_{arm}_s{SEED}" + (f"_t{TRAIN_SEED}" if TRAIN_SEED else "")
        result = RUNS_DIR / "bears" / f"{name}.json"
        if result.exists():
            print(f"[bears] {name}: done, skipped", flush=True)
            continue
        yaml = arm_list(arm)
        n_train = len((BEARS_DIR / f"arm_{arm}_s{SEED}.txt").read_text().split())
        epochs = epochs_for(n_train, ITERS)
        run_id = db.new_run(
            con,
            "det_bears",
            {
                "arm": arm,
                "seed": SEED,
                "train_seed": TRAIN_SEED,
                "epochs": epochs,
                "n_train": n_train,
                "iters": ITERS,
            },
        )
        weights, secs = train(name, yaml, epochs, start=BASE, val=False, seed=TRAIN_SEED)
        n, _ = ARMS[arm]
        db.insert_det_run(
            con, run_id, name, "bears", n, SEED, epochs, n_train, str(BASE), str(weights), secs
        )
        row = {
            "arm": arm,
            "train_seed": TRAIN_SEED,
            "epochs": epochs,
            "n_train": n_train,
            "train_min": secs / 60,
        }
        for split in ("dev", "test"):
            ap = evaluate(weights, BEARS_DIR / f"{split}.yaml", f"{name}_{split}")
            for cls_name, (ap50, ap5095) in ap.items():
                db.insert_det_ap(con, run_id, name, split, cls_name, ap50, ap5095)
            row[split] = {c: ap.get(c, (0.0, 0.0))[1] for c in NAMES}
            row[f"{split}_confusion"] = confusion(weights, split)
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text(json.dumps(row, indent=2))
        print(f"[bears] {name}: {row['test']} in {secs / 60:.0f} min", flush=True)


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}%" if b else "-"


def step_report() -> None:
    base = {s: confusion(BASE, s, base=True) for s in ("dev", "test")}
    done = [a for a in FIRST_ARMS if (RUNS_DIR / "bears" / f"bears_{a}_s{SEED}.json").exists()]
    rows = {
        a: json.loads((RUNS_DIR / "bears" / f"bears_{a}_s{SEED}.json").read_text()) for a in done
    }
    stats = json.loads((SYN_DIR / "label_stats.json").read_text())
    test = json.loads((BEARS_DIR / "manifest.json").read_text())["sets"]["test"]
    lines = [
        "# Experiment B: a new bear/panda detector",
        "",
        f"Seed {SEED}, {ITERS} optimizer steps per arm, from the base detector. D_test: "
        f"{test['bear_images']} bear and {test['panda_images']} panda images (Open Images, "
        f"labels checked) plus {test['negative_images']} look-alike images.",
        f"Synthetic set S: {stats['kept']} FLUX 3 layout images kept of {2 * N_PER_CLASS} "
        f"({stats['no_match']} without a matching OWLv2 box).",
        "",
        "| Arm | Bear AP | Panda AP | Mean | Panda → bear | Bear → panda | Missed | "
        "Negatives with a detection |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def conf_cells(c: dict) -> str:
        nb = sum(c[f"bear_as_{p}"] for p in (*NAMES, "missed"))
        npd = sum(c[f"panda_as_{p}"] for p in (*NAMES, "missed"))
        missed = c["bear_as_missed"] + c["panda_as_missed"]
        return (
            f"{pct(c['panda_as_bear'], npd)} | {pct(c['bear_as_panda'], nb)} | "
            f"{pct(missed, nb + npd)} | "
            f"{pct(c['neg_images_with_detection'], c['neg_images'])}"
        )

    lines.append(
        "| Base detector (COCO 'bear' output) | - | - | - | " + conf_cells(base["test"]) + " |"
    )
    for a, r in rows.items():
        t = r["test"]
        mean = sum(t.values()) / len(t)
        lines.append(
            f"| {a} | {100 * t['bear']:.1f} | {100 * t['panda']:.1f} | "
            f"{100 * mean:.1f} | " + conf_cells(r["test_confusion"]) + " |"
        )
    lines += ["", "AP50-95 × 100 on D_test. Confusion at confidence 0.25, IoU 0.5. D_dev:", ""]
    for a, r in rows.items():
        d = r["dev"]
        lines.append(
            f"- {a}: bear {100 * d['bear']:.1f}, panda {100 * d['panda']:.1f}, "
            f"{r['epochs']} epochs, {r['train_min']:.0f} min"
        )
    (REPORTS_DIR / "bears.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def neg_kinds() -> dict[str, str]:
    """D_test's images without a box, by the look-alike in them (Open Images labels). 'other':
    every box was dropped by the label check (not a bear or panda: wolverine, otter, ...)."""
    from agentic_synth.data.bears import CSV_DIR, CSV_FOR, NEGATIVES, read_csv
    from agentic_synth.tools.generate import label_path, read_yolo

    images = {}
    for split, name in CSV_FOR.items():
        images |= read_csv(CSV_DIR / name, split)
    out = {}
    for p in (BEARS_DIR / "test.txt").read_text().split():
        if read_yolo(label_path(Path(p))):
            continue
        im = images.get(Path(p).stem)
        names = {b.name for b in im.boxes} if im else set()
        out[p] = next((n for n in NEGATIVES if n in names), "other")
    return out


def step_lookalike() -> None:
    """Which look-alikes the false alarms are on: D_test negatives with any detection, by kind,
    for every trained arm, data seed and training seed -> runs/bears/lookalike.json. A model
    already in the file is kept as it is."""
    from collections import Counter

    from ultralytics import YOLO

    kinds = neg_kinds()
    paths = list(kinds)
    out: dict = {"images": dict(Counter(kinds.values())), "fired": {}}
    stored = RUNS_DIR / "bears" / "lookalike.json"
    if stored.exists() and json.loads(stored.read_text())["images"] == out["images"]:
        out["fired"] = json.loads(stored.read_text())["fired"]
    for f in sorted((RUNS_DIR / "bears").glob("bears_*_s?*.json")):
        if f.stem in out["fired"] or f.stem == "lookalike":
            continue
        model = YOLO(str(PROJECT / f.stem / "weights" / "last.pt"))
        fired: Counter = Counter()
        for k in range(0, len(paths), 32):
            batch = paths[k : k + 32]
            res = model.predict(batch, conf=CONF, device=config.DEVICE, verbose=False)
            fired.update(kinds[p] for p, r in zip(batch, res, strict=True) if len(r.boxes))
        out["fired"][f.stem] = dict(fired)
        print(f"[bears] {f.stem}: {dict(fired)}", flush=True)
    (RUNS_DIR / "bears" / "lookalike.json").write_text(json.dumps(out, indent=1))


def step_report2() -> None:
    """Every arm on every data seed it has: AP and false alarms on D_test, the change that the
    negatives or the control add to N + S on the same seed (paired), negatives against the
    control, and the false alarms by look-alike (after the lookalike step)."""
    rows = {}
    for a in ("real10", "real50", *NEW_ARMS):
        for sd in (0, 1, 2):
            f = RUNS_DIR / "bears" / f"bears_{a}_s{sd}.json"
            if f.exists():
                rows[a, sd] = json.loads(f.read_text())

    def metrics(r: dict, split: str = "test") -> dict:
        c, t = r[f"{split}_confusion"], r[split]
        nb = sum(c[f"bear_as_{p}"] for p in (*NAMES, "missed"))
        npd = sum(c[f"panda_as_{p}"] for p in (*NAMES, "missed"))
        return {
            "mean": 100 * sum(t.values()) / len(t),
            "bear": 100 * t["bear"],
            "panda": 100 * t["panda"],
            "fa": 100 * c["neg_images_with_detection"] / c["neg_images"],
            "missed": 100 * (c["bear_as_missed"] + c["panda_as_missed"]) / (nb + npd),
            "p2b": 100 * c["panda_as_bear"] / npd,
        }

    def agg(v: list[float]) -> str:
        if not v:
            return "-"
        m = sum(v) / len(v)
        return f"{m:.1f}" if len(v) == 1 else f"{m:.1f} ({min(v):.1f}–{max(v):.1f})"

    keys = (("mean", "AP mean"), ("bear", "bear AP"), ("panda", "panda AP"),
            ("fa", "look-alike images with a detection, %"), ("missed", "missed, %"),
            ("p2b", "panda → bear, %"))  # fmt: skip
    stats = json.loads((SYN2_DIR / "label_stats.json").read_text())
    lines = [
        "# Experiment B, round 2: hard negatives for the synthetic bears and pandas",
        "",
        f"D_test, AP50-95 × 100; detections at confidence {CONF}, IoU {MATCH_IOU}. Mean "
        "(range) over the data seeds each arm has. S: the 396 FLUX 3 layout images of the "
        f"first round. Negatives: {stats['negative_images']} free-mode images of "
        f"{len(LOOKALIKES)} look-alike animals ({', '.join(LOOKALIKES)}) in the bears' "
        f"scenes, no box. Control: {stats['control_images']} more free-mode bears and "
        "pandas.",
        "",
        "| arm | seeds | " + " | ".join(lab for _, lab in keys) + " |",
        "|---|---|" + "---|" * len(keys),
    ]
    for a in ("real10", *NEW_ARMS[:3], "real50", *NEW_ARMS[3:]):
        ms = [metrics(r) for (arm, _), r in rows.items() if arm == a]
        lines.append(
            f"| {a} | {len(ms)} | " + " | ".join(agg([m[k] for m in ms]) for k, _ in keys) + " |"
        )
    pairs = {"Change from adding images, same data seed (paired), points:": (
                 ("real10", "real10_synth"), ("real10_synth", "real10_neg"),
                 ("real10_synth", "real10_pos"), ("real50", "real50_synth"),
                 ("real50_synth", "real50_neg"), ("real50_synth", "real50_pos")),
             "Negatives against the control, the same number of images (paired), points:": (
                 ("real10_pos", "real10_neg"), ("real50_pos", "real50_neg"))}  # fmt: skip
    for title, comps in pairs.items():
        lines += [
            "",
            title,
            "",
            "| arm | vs | seeds | " + " | ".join(lab for _, lab in keys) + " |",
            "|---|---|---|" + "---|" * len(keys),
        ]
        for ref, a in comps:
            d = [
                {k: metrics(rows[a, sd])[k] - metrics(rows[ref, sd])[k] for k, _ in keys}
                for sd in (0, 1, 2)
                if (a, sd) in rows and (ref, sd) in rows
            ]
            cells = []
            for k, _ in keys:
                v = [x[k] for x in d]
                cells.append(
                    "-" if not v else f"{sum(v) / len(v):+.1f} ({min(v):+.1f} … {max(v):+.1f})"
                )
            lines.append(f"| {a} | {ref} | {len(d)} | " + " | ".join(cells) + " |")
    la = RUNS_DIR / "bears" / "lookalike.json"
    if la.exists():
        la = json.loads(la.read_text())
        kinds = sorted(la["images"], key=lambda k: (k == "other", -la["images"][k]))
        lines += [
            "",
            "Look-alike images with a detection, by what is in them, % (mean over the "
            "data seeds). 'other': Open Images called it a bear or panda, the label check "
            "said it is not (wolverine, otter, seal, red panda, ...); no negative of that "
            "kind was generated.",
            "",
            "| arm | " + " | ".join(f"{k} ({la['images'][k]})" for k in kinds) + " |",
            "|---|" + "---|" * len(kinds),
        ]
        for a in ("real10", *NEW_ARMS[:3], "real50", *NEW_ARMS[3:]):
            fired = [  # training seed 0 only: the models of the other seeds end in _t<k>
                v for n, v in la["fired"].items() if re.fullmatch(rf"bears_{a}_s\d", n)
            ]
            cells = [
                f"{100 * sum(f.get(k, 0) for f in fired) / len(fired) / la['images'][k]:.0f}"
                for k in kinds
            ]
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
    lines += ["", "New sets (OWLv2 checks):", "", "```", json.dumps(stats, indent=1), "```"]
    (REPORTS_DIR / "bears_negatives.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# --- figures for the README ------------------------------------------------------------------

BLUE, ORANGE, GRAY, DARK = "#2a78d6", "#d9822b", "#a3a29b", "#52514e"
INK, INK2 = "#0b0b0b", "#52514e"
GRID, SURFACE, AXIS = "#e1e0d9", "#fcfcfb", "#c3c2b7"


def figure_examples() -> Path:
    """Generated training images: S (layout mode, with its OWLv2 boxes) and the look-alikes."""
    import random

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rng = random.Random(0)
    synth = (BEARS_DIR / "synth.txt").read_text().split()
    pos = [p for p in synth if "/bear_" in p], [p for p in synth if "/panda_" in p]
    top = [(p, "bear") for p in rng.sample(pos[0], 4)]
    top += [(p, "panda") for p in rng.sample(pos[1], 3)]
    neg = (BEARS_DIR / "synth_neg.txt").read_text().split()
    kinds = ("red_panda", "raccoon", "skunk", "teddy_bear", "cow", "dog", "cat")
    names = {k: k.replace("_", " ") + (" (toy)" if k == "teddy_bear" else "") for k in kinds}
    bottom = [
        (rng.choice([p for p in neg if Path(p).name.startswith(k + "_")]), names[k]) for k in kinds
    ]
    fig, axes = plt.subplots(2, 7, figsize=(14, 5.2))
    fig.patch.set_facecolor(SURFACE)
    for row, items in enumerate((top, bottom)):
        for ax, (path, label) in zip(axes[row], items, strict=True):
            im = Image.open(path).convert("RGB")
            ax.imshow(im)
            if row == 0:
                W, H = im.size
                for _, (x1, y1, x2, y2) in gen.read_yolo(gen.label_path(Path(path))):
                    box = plt.Rectangle(
                        (x1 * W, y1 * H),
                        (x2 - x1) * W,
                        (y2 - y1) * H,
                        fill=False,
                        edgecolor="#ffd400",
                        linewidth=2,
                    )
                    ax.add_patch(box)
            ax.set_title(label, fontsize=10, color=INK)
            ax.axis("off")
    fig.text(
        0.01,
        0.955,
        "Synthetic set S: FLUX 3 Klein layout mode, boxes from OWLv2 (396 images)",
        fontsize=11,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.01,
        0.47,
        "Generated look-alikes with no box: Z-Image-Turbo (136 images, 7 kinds)",
        fontsize=11,
        color=INK,
        weight="bold",
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, hspace=0.35, wspace=0.05)
    out = REPORTS_DIR / "figures" / "bears_examples.jpg"
    fig.savefig(out, dpi=110, facecolor=SURFACE, pil_kwargs={"quality": 85})
    plt.close(fig)
    return out


# The README's tiles, picked by eye from S (with their OWLv2 boxes) and from the 136
# look-alikes (no box): one image per tile, so that a Markdown table lays them out.
TILES = (
    ("bear", "bear_layout_s0_0021"),
    ("bear", "bear_layout_s0_0004"),
    ("panda", "panda_layout_s0_0011"),
    ("panda", "panda_layout_s0_0003"),
    ("red_panda", "red_panda_free_s2_0009"),
    ("raccoon", "raccoon_free_s2_0012"),
    ("skunk", "skunk_free_s2_0017"),
    ("dog", "dog_free_s2_0007"),
)


def figure_tiles() -> list[Path]:
    """reports/figures/bearning/<name>.jpg: the TILES, each cut to 4:3 around its boxes (or the
    middle) and scaled to 400 x 300, with S's boxes drawn in."""
    from PIL import Image, ImageDraw

    images = {
        Path(p).stem: Path(p)
        for name in ("synth.txt", "synth_neg.txt")
        for p in (BEARS_DIR / name).read_text().split()
    }
    out_dir = REPORTS_DIR / "figures" / "bearning"
    out_dir.mkdir(parents=True, exist_ok=True)
    outs = []
    for i, (kind, stem) in enumerate(TILES):
        path = images[stem]
        im = Image.open(path).convert("RGB")
        W, H = im.size
        boxes = [
            (x1 * W, y1 * H, x2 * W, y2 * H)
            for _, (x1, y1, x2, y2) in gen.read_yolo(gen.label_path(path))
        ] if kind in ("bear", "panda") else []  # fmt: skip
        w = min(W, H * 4 / 3)
        h = w * 3 / 4
        if boxes:
            cx = (min(b[0] for b in boxes) + max(b[2] for b in boxes)) / 2
            cy = (min(b[1] for b in boxes) + max(b[3] for b in boxes)) / 2
        else:
            cx, cy = W / 2, H / 2
        left = min(max(cx - w / 2, 0), W - w)
        top = min(max(cy - h / 2, 0), H - h)
        tile = im.crop((round(left), round(top), round(left + w), round(top + h)))
        scale = 400 / tile.width
        tile = tile.resize((400, 300), Image.LANCZOS)
        draw = ImageDraw.Draw(tile)
        for x1, y1, x2, y2 in boxes:
            xy = [(x1 - left) * scale, (y1 - top) * scale, (x2 - left) * scale, (y2 - top) * scale]
            draw.rectangle(xy, outline="#ffd400", width=3)
        n = sum(k == kind for k, _ in TILES[:i]) + 1
        name = f"{kind}_{n}" if sum(k == kind for k, _ in TILES) > 1 else kind
        out = out_dir / f"{name}.jpg"
        tile.save(out, quality=85)
        outs.append(out)
    return outs


def figure_tradeoff() -> Path:
    """AP against look-alike false alarms per arm (D_test, mean of data seeds 0-2)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from agentic_synth.detector.bears_eval import rates

    def point(arm: str) -> tuple[float, float]:
        rs = [
            json.loads((RUNS_DIR / "bears" / f"bears_{arm}_s{s}.json").read_text())
            for s in (0, 1, 2)
        ]
        ap = sum(50 * (r["test"]["bear"] + r["test"]["panda"]) for r in rs) / len(rs)
        fa = sum(rates(r["test_confusion"])["fa"] for r in rs) / len(rs)
        return fa, ap

    arms = (
        ("real", "", "real images only", GRAY),
        ("s", "_synth", "+ synthetic set S (396 images)", DARK),
        ("neg", "_neg", "+ S + 136 generated look-alikes, no box", BLUE),
        ("pos", "_pos", "+ S + 136 more bears and pandas (control)", ORANGE),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    fig.patch.set_facecolor(SURFACE)
    for ax, n in zip(axes, (10, 50), strict=True):
        p = {k: point(f"real{n}{suf}") for k, suf, _, _ in arms}
        for a, b, color, ls in (("real", "s", DARK, "-"), ("s", "neg", BLUE, "-"),
                                ("s", "pos", ORANGE, (0, (4, 3)))):  # fmt: skip
            ax.annotate(
                "",
                xy=p[b],
                xytext=p[a],
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "lw": 2,
                    "ls": ls,
                    "shrinkA": 7,
                    "shrinkB": 7,
                },
            )
        for k, _, _, color in arms:
            ax.plot(
                *p[k],
                "o",
                color=color,
                markersize=10,
                markeredgecolor=SURFACE,
                markeredgewidth=2,
                zorder=3,
            )
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, labelsize=9, length=0)
        ax.set_xlim(0, 36)
        lo, hi = min(y for _, y in p.values()), max(y for _, y in p.values())
        ax.set_ylim(lo - 0.1 * (hi - lo) - 1, hi + 0.1 * (hi - lo) + 1)
        ax.set_xlabel("look-alike images with a detection, %", color=INK2, fontsize=9)
        ax.set_ylabel("D_test AP", color=INK2, fontsize=9)
        ax.set_title(f"{n} real images per class", color=INK, fontsize=11, loc="left")
    handles = [Line2D([], [], marker="o", linestyle="", color=c, markersize=9) for *_, c in arms]
    fig.legend(
        handles,
        [lab for _, _, lab, _ in arms],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    out = REPORTS_DIR / "bears_tradeoff.png"
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return out


def step_figures() -> None:
    for out in (figure_examples(), figure_tradeoff()):
        print(f"wrote {out}")


def step_tiles() -> None:
    for out in figure_tiles():
        print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("step", choices=["gen", "label", "train", "report", "all", "gen2", "label2",
                                    "lookalike", "report2", "figures", "tiles"])  # fmt: skip
    p.add_argument("--seed", type=int, default=0, help="data seed (D_real and negatives)")
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(FIRST_ARMS))
    p.add_argument(
        "--train-seed",
        type=int,
        default=0,
        help="train: the training's own seed; not 0 adds _t<seed> to the run's name",
    )
    args = p.parse_args()
    global SEED, TRAIN_SEED
    SEED, TRAIN_SEED = args.seed, args.train_seed
    steps = {
        "gen": step_gen,
        "label": step_label,
        "train": lambda: step_train(tuple(args.arms)),
        "report": step_report,
    }
    extra = {
        "gen2": step_gen2,
        "label2": step_label2,
        "lookalike": step_lookalike,
        "report2": step_report2,
        "figures": step_figures,
        "tiles": step_tiles,
    }
    if args.step in extra:
        extra[args.step]()
        return
    for name, fn in steps.items():
        if args.step in (name, "all"):
            fn()


if __name__ == "__main__":
    main()
