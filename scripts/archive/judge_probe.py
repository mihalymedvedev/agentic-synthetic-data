"""Candidate judge checks, measured against the person's labels before any goes in the judge.

The person's labels (docs/experiment_a.md, "The judge, checked against a person") showed what the
judge misses: implausible placement in insert mode, wrong extra target boxes, meter boxes with
the pole, and a STOP question that fails the back of a sign. Each candidate below targets one of
these; `run` asks the VLM and caches the answers, `eval` picks the checks on a dev split and
reports them on a held-out split.

- place_*: is the object where and how big it could really be (full image, every class)
- complete: every object of the class has a yellow box (boxes drawn on the image)
- text_*: stop signs only, asked the other way round, so a sign without text is not a failure
- crop: "Is this a <class>?" on every target box, not only the main one
- head: parking meters only, tight crop: the head without the pole (COCO boxes only the head)

Usage:
  uv run python scripts/archive/judge_probe.py run runs/gen/judge_pool   # VLM, cached, ~15 min
  uv run python scripts/archive/judge_probe.py eval runs/gen/judge_pool  # -> reports/judge_probe.md
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from agentic_synth.config import REPO_ROOT, REPORTS_DIR
from agentic_synth.data.splits import TARGETS
from agentic_synth.metrics import auc, scores
from agentic_synth.tools import judge as jd

OUT = REPO_ROOT / "runs" / "judge_probe"
# question, asked on, applies to; "inv" means a "yes" is the bad answer
QUESTIONS = {
    "place_a": ("Does the {c} look naturally placed in this scene, at a realistic size and "
                "position?", "image", None),
    "place_b": ("Could a real {c} stand exactly there, at that size, in this scene?",
                "image", None),
    "place_c": ("Is anything strange or impossible about where the {c} is or how big it is?",
                "image", None),
    "complete": ("Does every {c} in this image have a yellow box around it?", "boxed", None),
    "text_a": ("Is there any text on the sign other than the word STOP?", "image", "stop sign"),
    "text_b": ("Is the lettering on the sign misspelled or garbled?", "image", "stop sign"),
}  # fmt: skip
INVERTED = {"place_c", "text_a", "text_b"}
CROP_Q = "Is this a {c}?"
HEAD_Q = "Does this picture show the head of a parking meter with little or no pole below it?"
TEST_EVERY = 3  # every 3rd image of each class x mode cell is held out


def load(folder: Path):
    labels = {d["image_id"]: d for d in json.loads((folder / "labels.json").read_text())}
    judged = {j["image_id"]: j for j in json.loads((folder / "judge.json").read_text())}
    human = json.loads((folder / "human.json").read_text())
    return labels, judged, human


def target_boxes(lab: dict) -> list[dict]:
    return [b for b in lab["boxes"] if b["class_name"] in TARGETS]


def boxed(lab: dict, out: Path) -> Path:
    img = Image.open(lab["path"]).convert("RGB")
    d = ImageDraw.Draw(img)
    for b in target_boxes(lab):
        d.rectangle(b["box"], outline=(255, 210, 0), width=max(3, img.width // 200))
    img.save(out, quality=90)
    return out


def run(folder: Path) -> None:
    from agentic_synth.models.vlm import Vlm

    labels, _, human = load(folder)
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    cache_path = OUT / "answers.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    vlm = Vlm()
    todo = 0
    for i in sorted(human):
        lab = labels[i]
        cls, path = lab["class_name"], Path(lab["path"])
        jobs = []
        for key, (q, on, only) in QUESTIONS.items():
            if only and only != cls:
                continue
            img = boxed(lab, OUT / "img" / f"{i}_boxed.jpg") if on == "boxed" else path
            jobs.append((key, img, q.format(c=cls)))
        for k, b in enumerate(target_boxes(lab)):
            c = jd.crop(path, b["box"], OUT / "img" / f"{i}_crop{k}.jpg")
            jobs.append((f"crop{k}", c, CROP_Q.format(c=b["class_name"])))
            if b["class_name"] == "parking meter":
                t = jd.crop(path, b["box"], OUT / "img" / f"{i}_tight{k}.jpg", pad=0.0)
                jobs.append((f"head{k}", t, HEAD_Q))
        for key, img, q in jobs:
            if f"{i}|{key}" in cache:
                continue
            cache[f"{i}|{key}"] = round(vlm.p_yes(img, q), 4)
            todo += 1
            if todo % 25 == 0:
                cache_path.write_text(json.dumps(cache, indent=0))
                print(f"{todo} answers", flush=True)
    cache_path.write_text(json.dumps(cache, indent=0))
    vlm.close()
    print(f"done, {todo} new answers, {len(cache)} in the cache")


def split(labels: dict, human: dict) -> dict[str, str]:
    cells: dict[tuple, list[str]] = {}
    for i in sorted(human):
        cells.setdefault((labels[i]["class_name"], labels[i]["mode"]), []).append(i)
    out = {}
    for ids in cells.values():
        random.Random(0).shuffle(ids)
        out |= {i: "test" if k % TEST_EVERY == 0 else "dev" for k, i in enumerate(ids)}
    return out


def features(i: str, lab: dict, j: dict, ans: dict) -> dict:
    f = {k: j[k] for k in ("p_present", "p_real", "p_crop", "p_extra")}
    f["ground_ok"], f["iou_ground"] = j["ground_ok"], j["iou_ground"] or 0.0
    f["ground_strict"] = f["iou_ground"] >= jd.GROUND_IOU
    for key in QUESTIONS:
        if f"{i}|{key}" in ans:
            v = ans[f"{i}|{key}"]
            f[key] = 1 - v if key in INVERTED else v
        else:
            f[key] = 1.0  # question does not apply to this class
    boxes = target_boxes(lab)
    f["crop_extra"] = min([ans[f"{i}|crop{k}"] for k in range(1, len(boxes))], default=1.0)
    f["head"] = min(
        [ans[f"{i}|head{k}"] for k, b in enumerate(boxes) if b["class_name"] == "parking meter"],
        default=1.0,
    )
    f["n_extra"] = len(boxes) - 1
    return f


def best_threshold(rows: list[dict], key: str, gate: str | None) -> tuple[float, dict]:
    truth = [r["good"] for r in rows]
    best = None
    for t in [round(0.05 * k, 2) for k in range(1, 20)]:
        s = scores([r[key] >= t and (r[gate] if gate else True) for r in rows], truth)
        if best is None or s["kappa"] > best[1]["kappa"]:
            best = (t, s)
    return best


def evaluate(folder: Path) -> None:
    labels, judged, human = load(folder)
    ans = json.loads((OUT / "answers.json").read_text())
    part = split(labels, human)
    rows = []
    for i, h in human.items():
        rows.append(
            features(i, labels[i], judged[i], ans)
            | {
                "id": i,
                "good": h["verdict"] == "good",
                "part": part[i],
                "cls": labels[i]["class_name"],
                "mode": labels[i]["mode"],
            }
        )
    dev = [r for r in rows if r["part"] == "dev"]
    test = [r for r in rows if r["part"] == "test"]
    pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    lines = [
        f"# Candidate judge checks: `{folder}`",
        "",
        f"{len(rows)} labelled images: dev {len(dev)}, held-out test {len(test)} "
        f"(every {TEST_EVERY}rd image of each class x mode cell, seed 0). Checks and "
        "thresholds are chosen on dev only.",
        "",
        "## Single checks, ROC AUC on dev",
        "",
        "| check | all | applies to | AUC there |",
        "|---|---|---|---|",
    ]
    single = [
        "p_present",
        "p_real",
        "p_crop",
        "p_extra",
        "iou_ground",
        *QUESTIONS,
        "crop_extra",
        "head",
    ]
    applies = {
        "p_extra": lambda r: r["cls"] == "stop sign",
        "text_a": lambda r: r["cls"] == "stop sign",
        "text_b": lambda r: r["cls"] == "stop sign",
        "head": lambda r: r["cls"] == "parking meter",
        "crop_extra": lambda r: r["n_extra"] > 0,
    }
    for key in single:
        a = auc([r[key] for r in dev], [r["good"] for r in dev])
        sel = [r for r in dev if applies.get(key, lambda r: r["mode"] == "insert")(r)]
        b = auc([r[key] for r in sel], [r["good"] for r in sel])
        where = (
            "insert images"
            if key not in applies
            else {
                "p_extra": "stop signs",
                "text_a": "stop signs",
                "text_b": "stop signs",
                "head": "parking meters",
                "crop_extra": "images with extra boxes",
            }[key]
        )
        lines.append(f"| {key} | {a:.2f} | {where} ({len(sel)}) | {b:.2f} |")

    def pick(keys: list[str]) -> str:
        return max(keys, key=lambda k: auc([r[k] for r in dev], [r["good"] for r in dev]))

    place, text = pick(["place_a", "place_b", "place_c"]), pick(["text_a", "text_b"])
    base = ["p_present", "p_real", "p_crop", text, place, "head"]
    combos = {
        "v1 (day 3)": ["p_present", "p_real", "p_crop", "p_extra"],
        f"v1, {text} for p_extra": ["p_present", "p_real", "p_crop", text],
        f"+ {place}": ["p_present", "p_real", "p_crop", text, place],
        "+ head": base,
        "+ head, no p_real": [k for k in base if k != "p_real"],
        "+ head + crop_extra (image fails)": [*base, "crop_extra"],
        "+ head + complete": [*base, "complete"],
    }
    lines += [
        "",
        f"Best placement wording on dev: `{place}`; best text wording: `{text}`.",
        "",
        "## Combinations: score = product of the checks",
        "",
        "Threshold picked on dev (best kappa); the test columns use that threshold.",
        "",
        "| checks | box rule | dev kappa | threshold | test precision | test recall | "
        "test kappa | test accuracy |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, keys in combos.items():
        for r in rows:
            r[name] = 1.0
            for k in keys:
                r[name] *= r[k]
        for gate in ("ground_ok", "ground_strict", None):
            t, d = best_threshold(dev, name, gate)
            s = scores(
                [r[name] >= t and (r[gate] if gate else True) for r in test],
                [r["good"] for r in test],
            )
            lines.append(
                f"| {name} | {gate or 'none'} | {d['kappa']:.2f} | {t} | "
                f"{pct(s['precision'])} | {pct(s['recall'])} | {s['kappa']:.2f} | "
                f"{pct(s['accuracy'])} |"
            )
    (OUT / "rows.json").write_text(json.dumps(rows, indent=0))
    (REPORTS_DIR / "judge_probe.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["run", "eval"])
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    (run if args.cmd == "run" else evaluate)(args.folder)


if __name__ == "__main__":
    main()
