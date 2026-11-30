"""How well the look-alike check works: v1 (the first eight runs) and v2 (every later run, and the
code now), on stored images.

  score   OWLv2's score for every word in VOCAB on every box, and the VLM's P(yes) for
          check.VLM_QUESTION, on every study image -> runs/checkv2/scores.json, vlm.json (about
          6 + 40 min on the M3 Max; resumable)
  report  reports/check.md

The study images (nothing is generated or trained here):
- generated look-alikes: every image without a box that the data agents generated (runs/improve,
  runs/rounds). The runs did not name each image's animal, so CAPTION_ANIMAL reads it from the
  caption;
- real look-alikes: D_dev and D_val photos with no bear or panda that Open Images labels as one of
  the look-alike kinds (KIND_ANIMAL);
- bears and pandas: the generated ones the check kept, and the D_dev and D_val photos (Open
  Images labels). Each one is checked once as each animal in CATCH_AS: a look-alike request
  that came out as a bear or a panda should be dropped.

Usage: uv run python scripts/check_eval.py score | report
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from agentic_synth.config import REPORTS_DIR, RUNS_DIR
from agentic_synth.data.bears import BEARS_DIR, NAMES
from agentic_synth.improve import check

OUT = RUNS_DIR / "checkv2"
REPO = RUNS_DIR.parent
# the animal a caption shows, for runs made before the tool asked for it; the first match wins
CAPTION_ANIMAL = [
    ("red panda", "red panda"), ("raccoon dog", "raccoon dog"), ("raccoon", "raccoon"),
    ("skunk", "skunk"), ("wolverine", "wolverine"), ("honey badger", "honey badger"),
    ("badger", "badger"), ("tasmanian devil", "tasmanian devil"), ("binturong", "binturong"),
    ("coati", "coati"), ("civet", "civet"), ("lemur", "lemur"), ("colobus", "colobus monkey"),
    ("gorilla", "gorilla"), ("chimpanzee", "chimpanzee"), ("tapir", "tapir"),
    ("teddy bear", "teddy bear"), ("plush toy", "stuffed toy"),
    ("wolf", "wolf"), ("fox", "fox"),
    ("dog", "dog"), ("chow chow", "dog"), ("mastiff", "dog"), ("collie", "dog"),
    ("terrier", "dog"), ("husky", "dog"),
    ("cow", "cow"), ("calf", "cow"), ("holstein", "cow"),
    ("beaver", "beaver"), ("otter", "otter"), ("marmot", "marmot"), ("groundhog", "groundhog"),
    ("capybara", "capybara"), ("wombat", "wombat"), ("koala", "koala"), ("boar", "wild boar"),
    ("bison", "bison"), ("moose", "moose"), ("sea lion", "sea lion"), ("walrus", "walrus"),
    ("seal", "seal"), ("goat", "goat"), ("guinea pig", "guinea pig"), ("rabbit", "rabbit"),
    ("alpaca", "alpaca"), ("sheep", "sheep"), ("cat", "cat"),
]  # fmt: skip
KIND_ANIMAL = {"red panda": "red panda", "teddy bear": "teddy bear", "raccoon": "raccoon",
               "skunk": "skunk", "cattle": "cow", "dog": "dog", "cat": "cat"}  # fmt: skip
CATCH_AS = ["red panda", "raccoon", "skunk", "dog", "cat", "cow", "teddy bear", "lemur",
            "badger", "wolverine", "tasmanian devil", "binturong"]  # fmt: skip
VOCAB = sorted(
    set(check.QUERIES)
    | {"animal", "look-alike animal"}
    | {a for _, a in CAPTION_ANIMAL}
    | set(KIND_ANIMAL.values())
)
CLAUDE = ("a1", "a2", "c1", "c2")
# Open Images labels found wrong while reading this report's photos
WRONG_LABEL = {
    "a5a331a4eaa9ee53": "D_dev, a tree kangaroo labelled bear",
    "0d2d253038447574": "D_val, white paws labelled bear",
    "1b1e2325a7b33cea": "D_val, ruffed lemurs labelled panda",
}
# labelled panda, but a toy or a costume: the D_dev label review drops such photos
NOT_ANIMAL = {
    "2ddf4a861a2f41bc": "D_val, a person in a panda costume",
    "54a29e0049576306": "D_val, a stuffed toy panda",
}


def log(msg: str) -> None:
    print(f"[check] {msg}", flush=True)


def rel(p: str | Path) -> str:
    p = Path(p)
    return str(p.resolve().relative_to(REPO)) if p.is_absolute() else str(p)


def caption_animal(caption: str) -> str | None:
    c = caption.lower()
    return next((a for k, a in CAPTION_ANIMAL if k in c), None)


def study_images() -> list[dict]:
    from agentic_synth.tools.generate import label_path, read_yolo

    rows = []
    for d in sorted([*RUNS_DIR.glob("improve/*/g*"), *RUNS_DIR.glob("rounds/*/g*")]):
        if not (d / "result.json").exists() or not (d / "kept.txt").exists():
            continue
        spec = json.loads((d / "spec.json").read_text())
        res = json.loads((d / "result.json").read_text())
        dropped = {Path(p).name: why for p, why in res.get("dropped_images", [])}
        kept = {Path(p).name for p in (d / "kept.txt").read_text().split()}
        for meta in sorted((d / "raw").glob("*.json")):
            m, png = json.loads(meta.read_text()), meta.with_suffix(".png")
            if png.exists():
                rows.append(
                    {
                        "set": "gen_pos" if spec["subject"] in NAMES else "gen_neg",
                        "path": rel(png),
                        "run": f"{d.parent.parent.name}/{d.parent.name}",
                        "job": d.name,
                        "subject": spec["subject"],
                        "animal": m["class_name"],
                        "prompt": m["prompt"],
                        "recorded": "kept" if png.name in kept else dropped.get(png.name, "?"),
                    }
                )
    for split in ("dev", "val"):
        kinds = json.loads((BEARS_DIR / f"{split}_neg_kinds.json").read_text())
        for p in (BEARS_DIR / f"{split}.txt").read_text().split():
            boxes = read_yolo(label_path(Path(p)))
            classes = sorted({NAMES[c] for c, _ in boxes})
            rows.append(
                {
                    "set": f"real_{split}",
                    "path": rel(p),
                    "classes": classes,
                    "kind": None if classes else kinds.get(p, "other"),
                }
            )
    return rows


def step_score() -> None:
    from agentic_synth.models.owlv2 import Owlv2
    from agentic_synth.models.vlm import Vlm

    OUT.mkdir(parents=True, exist_ok=True)
    sf, vf = OUT / "scores.json", OUT / "vlm.json"
    if sf.exists():
        log(f"{sf} exists, OWLv2 skipped")
    else:
        rows = study_images()
        owl, t0 = Owlv2(), time.time()
        for k, r in enumerate(rows):
            r["scores"] = [list(s) for s in owl.box_scores(REPO / r["path"], VOCAB)]
            if k % 200 == 0:
                log(f"OWLv2 {k}/{len(rows)}, {time.time() - t0:.0f} s")
        owl.close()
        sf.write_text(json.dumps({"vocab": VOCAB, "rows": rows}))
    rows = json.loads(sf.read_text())["rows"]
    done = json.loads(vf.read_text()) if vf.exists() else {}
    todo = [r["path"] for r in rows if r["path"] not in done]
    if todo:
        vlm, t0 = Vlm(), time.time()
        for k, p in enumerate(todo):
            done[p] = round(vlm.p_yes(REPO / p, check.VLM_QUESTION), 4)
            if k % 100 == 0:
                vf.write_text(json.dumps(done))
                log(f"VLM {k}/{len(todo)}, {time.time() - t0:.0f} s")
        vlm.close()
        vf.write_text(json.dumps(done))


# ------------------------------------------------------------------------------ the rules


class Study:
    def __init__(self) -> None:
        data = json.loads((OUT / "scores.json").read_text())
        self.vocab = {q: i for i, q in enumerate(data["vocab"])}
        self.rows = data["rows"]
        self.vlm = json.loads((OUT / "vlm.json").read_text())

    def boxes(self, r: dict, animal: str) -> list[tuple[float, float, float]]:
        idx = [self.vocab[q] for q in (*check.QUERIES, animal)]
        out = []
        for s in r["scores"]:
            t = tuple(s[i] for i in idx)
            if max(t) >= 0.1:
                out.append(t)
        return out

    def decide(self, rule: str, r: dict, animal: str) -> str:
        """kept | sees | not found, for image r checked as `animal`."""
        b = self.boxes(r, animal)
        if rule == "v1":
            why = check.v1(b, animal)
        else:
            why = check.v2(b, animal, lambda: self.vlm[r["path"]])
        return (
            "kept" if why is None else ("not found" if why.startswith("OWLv2 does not") else "sees")
        )


def named_animal(r: dict) -> str:
    """The animal the image shows: from Open Images for real photos; the caption's animal for a
    run that asked for a group word like "animal"; else the job's subject."""
    if r["set"].startswith("real"):
        return KIND_ANIMAL[r["kind"]]
    if r["subject"].lower() in check.GROUP_WORDS:
        return caption_animal(r["prompt"])
    return r["animal"]


def is_claude(r: dict) -> bool:
    return r["run"].split("/")[1] in CLAUDE


def lookalike_sets(st: Study) -> dict[str, list[dict]]:
    sets = defaultdict(list)
    for r in st.rows:
        if r["set"] == "gen_neg":
            sets["claude" if is_claude(r) else "qwen"].append(r)
        elif r["set"].startswith("real") and not r["classes"] and r["kind"] in KIND_ANIMAL:
            sets[r["set"]].append(r)
    return sets


def target_sets(st: Study) -> dict[str, list[dict]]:
    sets = defaultdict(list)
    for r in st.rows:
        if r["set"] == "gen_pos" and r["recorded"] == "kept":
            sets["gen"].append(r)
        elif r["set"].startswith("real") and r["classes"]:
            sets[r["set"]].append(r)
    return sets


RULES = {  # name -> (rule, how the animal is named)
    "v1 as the runs used it: the job's subject": ("v1", "subject"),
    "v1 with each image's animal": ("v1", "named"),
    "v2 (the code now)": ("v2", "named"),
}


def outcome(st: Study, rule: str, naming: str, r: dict) -> str:
    animal = named_animal(r) if naming == "named" or r["set"].startswith("real") else r["subject"]
    return st.decide(rule, r, animal)


def v2_keeps(st: Study) -> dict[str, bool]:
    """Every generated look-alike of the Claude Code runs: kept by v2? (scripts/check_retrain.py)"""
    return {
        r["path"]: st.decide("v2", r, named_animal(r)) == "kept"
        for r in lookalike_sets(st)["claude"]
    }


def pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "-"


def step_report() -> None:
    st = Study()
    looks, targets = lookalike_sets(st), target_sets(st)
    real_looks = looks["real_dev"] + looks["real_val"]
    real_targets = targets["real_dev"] + targets["real_val"]
    rows = []
    for name, (rule, naming) in RULES.items():
        kept = {
            k: sum(outcome(st, rule, naming, r) == "kept" for r in v)
            for k, v in (("claude", looks["claude"]), ("qwen", looks["qwen"]), ("real", real_looks))
        }
        through = {}
        for k, v in (("gen", targets["gen"]), ("real", real_targets)):
            through[k] = sum(st.decide(rule, r, a) == "kept" for r in v for a in CATCH_AS)
        rows.append(
            f"| {name} | {pct(kept['claude'], len(looks['claude']))} | "
            f"{pct(kept['qwen'], len(looks['qwen']))} | "
            f"{pct(kept['real'], len(real_looks))} | "
            f"{through['gen']} of {len(targets['gen']) * len(CATCH_AS)} | "
            f"{through['real']} of {len(real_targets) * len(CATCH_AS)} |"
        )
    # the Claude Code look-alikes by animal, as run and under v2
    by = defaultdict(Counter)
    for r in looks["claude"]:
        a = named_animal(r)
        by[a]["n"] += 1
        by[a]["v1"] += outcome(st, "v1", "subject", r) == "kept"
        by[a]["v2"] += outcome(st, "v2", "named", r) == "kept"
    top = sorted(by.items(), key=lambda kv: -kv[1]["n"])
    big = [(a, c) for a, c in top if c["n"] >= 5]
    rest = Counter()
    for _, c in top[len(big) :]:
        rest.update(c)
    by_rows = [f"| {a} | {c['n']} | {c['v1']} | {c['v2']} |" for a, c in big]
    by_rows.append(
        f"| {len(top) - len(big)} other animals | {rest['n']} | {rest['v1']} | {rest['v2']} |"
    )
    # what v2 still drops, and the bears and pandas each version lets through
    v2_drops = [r for r in looks["claude"] if outcome(st, "v2", "named", r) != "kept"]
    through = {
        v: {(r["path"], a) for r in real_targets for a in CATCH_AS if st.decide(v, r, a) == "kept"}
        for v in ("v1", "v2")
    }
    wrong = {r["path"] for r in real_targets if Path(r["path"]).stem in WRONG_LABEL}
    toys = {r["path"] for r in real_targets if Path(r["path"]).stem in NOT_ANIMAL}
    ok = {v: {x for x in pairs if x[0] not in wrong | toys} for v, pairs in through.items()}
    toy_pairs = defaultdict(list)
    for p, a in sorted(through["v2"]):
        if p in toys:
            toy_pairs[p].append(a)
    same = defaultdict(list)
    for p, a in sorted(ok["v2"]):
        same[p].append(a)
    gen_looks = [r for r in st.rows if r["set"] == "gen_neg"]
    recorded = {"kept": "kept", check.SEES_V1: "sees"}
    agree = sum(
        recorded.get(r["recorded"], "not found") == st.decide("v1", r, r["subject"])
        for r in gen_looks
    )
    q1 = [r for r in looks["qwen"] if r["run"] == "improve/q1"]
    q1_v2 = Counter(outcome(st, "v2", "named", r) for r in q1)
    classes = {r["path"]: ", ".join(r["classes"]) for r in real_targets}
    images = [
        (
            "look-alikes generated by the Claude Code runs (a1, a2, c1, c2)",
            len(looks["claude"]),
            "looked at on contact sheets: none shows a bear or a panda",
        ),
        (
            "look-alikes generated by the Qwen runs (q1, q2)",
            len(looks["qwen"]),
            "in q1 the captions named no animal; its images show trees, city scenes and a person",
        ),
        (
            "real look-alikes, D_dev and D_val",
            f"{len(looks['real_dev'])} + {len(looks['real_val'])}",
            "Open Images: teddy bear, red panda, raccoon, skunk, cattle, dog or cat; no bear or "
            "panda",
        ),
        ("bears and pandas, generated and kept by the check", len(targets["gen"]), ""),
        ("bears and pandas, real, D_dev and D_val", len(real_targets), "Open Images labels"),
    ]
    # the scored images that are in none of the report's sets
    n_used = sum(len(v) for v in (*looks.values(), *targets.values()))
    n_dropped = sum(r["set"] == "gen_pos" and r["recorded"] != "kept" for r in st.rows)
    n_other = sum(
        r["set"] == "real_dev" and not r["classes"] and r["kind"] not in KIND_ANIMAL
        for r in st.rows
    )
    if n_used + n_dropped + n_other != len(st.rows):
        raise SystemExit(
            f"{len(st.rows)} scored images are not the {n_used} of the report's sets, "
            f"{n_dropped} dropped bears and pandas and {n_other} other D_dev photos"
        )
    text = TEMPLATE.format(
        question=check.VLM_QUESTION,
        n_images=len(st.rows),
        n_used=n_used,
        n_unused=len(st.rows) - n_used,
        n_dropped=n_dropped,
        n_other=n_other,
        images="\n".join(f"| {a} | {b} | {c} |" for a, b, c in images),
        header="| check | Claude Code look-alikes kept | Qwen look-alikes kept | real look-alikes "
        "kept | generated bears / pandas let through | real bears / pandas let through |",
        table="\n".join(rows),
        by_animal="\n".join(by_rows),
        n_as=len(CATCH_AS),
        catch_as=", ".join(CATCH_AS),
        v2_drops="\n".join(
            f"  - `{Path(r['path']).name}` in {r['run']}/{r['job']}: "
            f"“{r['prompt']}” (VLM P(yes) {st.vlm[r['path']]:.2f})"
            for r in v2_drops
        ),
        n_same=len(ok["v2"]),
        n_same_photos=len(same),
        same_as_v1="the same pairs as v1"
        if ok["v1"] == ok["v2"]
        else f"against {len(ok['v1'])} for v1",
        same_list="\n".join(
            f"  - `{Path(p).stem}` ({classes[p]}), as {', '.join(a)}" for p, a in same.items()
        ),
        toy_list="\n".join(
            f"  - `{Path(p).stem}`: {NOT_ANIMAL[Path(p).stem]}, as {', '.join(a)}"
            for p, a in toy_pairs.items()
        ),
        wrong_v2=sum(p in wrong for p, _ in through["v2"]),
        wrong_v1=sum(p in wrong for p, _ in through["v1"]),
        wrong_list="\n".join(
            f"  - `{Path(p).stem}`: {WRONG_LABEL[Path(p).stem]} (VLM P(yes) {st.vlm[p]:.2f})"
            for p in sorted(wrong)
        ),
        agree=agree,
        n_gen_looks=len(gen_looks),
        q1_n=len(q1),
        q1_nf=q1_v2["not found"],
        q1_kept=q1_v2["kept"],
        retrain=retrain_section(st),
    )
    (REPORTS_DIR / "check.md").write_text(text)
    log(f"wrote {REPORTS_DIR / 'check.md'}")


def half_up(x: float, places: int = 1) -> str:
    """Rounded half up, once, as in the README."""
    from decimal import ROUND_HALF_UP, Decimal

    return str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


RUN_LABEL = {
    "a1": "Claude Code, run 1 (a1)",
    "a2": "Claude Code, run 2 (a2)",
    "c1": "Claude Code in rounds, run 1 (c1)",
    "c2": "Claude Code in rounds, run 2 (c2)",
}


def retrain_section(st: Study) -> str:
    """The README's Claude Code rows next to the same sets with the look-alikes v2 keeps
    (scripts/check_retrain.py, runs/checkv2/retrain.json)."""
    f = OUT / "retrain.json"
    if not f.exists():
        return "Not run yet: `zsh scripts/check_queue.sh`."
    d = json.loads(f.read_text())
    d.pop("target_recall")
    red = Counter(  # red pandas among the look-alikes added back, per run
        r["path"].split("/")[2]
        for r in lookalike_sets(st)["claude"]
        if named_animal(r) == "red panda"
        and outcome(st, "v1", "subject", r) != "kept"
        and outcome(st, "v2", "named", r) == "kept"
    )

    def mean(rows: list[dict], key: str) -> float:
        return sum(x[key] for x in rows) / len(rows)

    cols = [("map50_95", "mAP50-95"), ("map50", "mAP50"), ("p", "P"), ("r", "R"),
            ("fa", "false alarms at 0.25, %"), ("fa_eq", "false alarms at equal recall, %"),
            ("red_panda", "false alarms on the 65 red pandas at 0.25, %")]  # fmt: skip
    keys = [k for k, _ in cols]
    ctl = d.pop("control")["v1"]
    lines = [
        "| image sets | look-alikes added | " + " | ".join(lab for _, lab in cols) + " |",
        "|---|---|" + "---|" * len(cols),
        "| control: the start set + 136 more generated bears and pandas | | "
        + " | ".join(half_up(mean(ctl, k)) for k in keys)
        + " |",
    ]

    def signed(x: float) -> str:
        return ("+" if x >= 0 else "−") + half_up(abs(x))

    change = {k: [] for k in ("fa_eq", "red_panda", "map50_95")}
    for run, x in d.items():
        v1, v2 = x["v1"], x["v2"]
        cells = [f"{half_up(mean(v1, k))} → {half_up(mean(v2, k))}" for k in keys]
        added = f"{x['added']}, {red[run]} of them red pandas"
        lines.append(f"| {RUN_LABEL[run]} | {added} | " + " | ".join(cells) + " |")
        for k, row in change.items():
            row.append(", ".join(signed(b[k] - a[k]) for a, b in zip(v1, v2, strict=True)))
    per_seed = [
        "| v2 − v1, on data seeds 0, 1, 2 | " + " | ".join(d) + " |",
        "|---|" + "---|" * len(d),
        "| false alarms at equal recall, points | " + " | ".join(change["fa_eq"]) + " |",
        "| false alarms on red pandas at 0.25, points | " + " | ".join(change["red_panda"]) + " |",
        "| mAP50-95 | " + " | ".join(change["map50_95"]) + " |",
    ]
    return (
        "\n".join(lines)
        + "\n\nEach cell: v1 (the README's row) → v2, the mean over data seeds 0-2 at training"
        " seed 0. mAP50-95, mAP50, P and R: Ultralytics' validation, × 100, with P and R at the"
        " confidence that maximises F1 ([val_metrics.md](val_metrics.md)). At equal recall, each"
        " model's threshold is moved until it finds as many bears and pandas as the control does"
        " at 0.25, as in the README ([matched_recall.md](matched_recall.md)).\n\n"
        + "\n".join(per_seed)
        + "\n\nA training seed alone moves mAP50-95 by 0.6 on average (at most 1.6), and false"
        " alarms by 2.0 points at 0.25 (at most 4.1) and 2.6 at equal recall (at most 8.3)"
        " ([matched_recall.md](matched_recall.md))."
    )


TEMPLATE = """# The look-alike check

Every generated image meant to have no box (a look-alike: a red panda, a raccoon, ...) is checked
before it can join a training set. If it shows a bear or a giant panda, the detector would learn
to ignore one. If it does not show its animal, it adds little. The rules are in
[improve/check.py](../src/agentic_synth/improve/check.py):

- **v1, used by the first eight data-agent runs:** OWLv2 labels each box bear, giant panda
  or the job's subject, whichever scores highest. The image is dropped if a box is labelled
  bear or giant panda at 0.3 or more (for a red panda only bear counts), and kept only if a
  box is labelled the subject at 0.2 or more.
- **v2, in the code now, used by every later run (q3 to q5, w1 to w9, b1 to b10):** each
  image names its animal, and its caption must name it too. OWLv2 must find the animal (some
  box scores it 0.2 or more). The
  image is dropped as a bear or giant panda only if OWLv2 scores a box as one at 0.3 or more
  and above the animal, and the local VLM (Qwen3.5-9B) also answers yes to “{question}”.

The data agents found v1's flaw themselves: their reports name the dropped red pandas,
wolverines and badgers, and propose naming the species or comparing OWLv2's scores
([a1](../evidence/runs/improve/a1/report.md), [a2](../evidence/runs/improve/a2/report.md),
[c1](../evidence/runs/rounds/c1/report.md), [c2](../evidence/runs/rounds/c2/report.md)). v2 is
that check, with the VLM as a second opinion.

No image was generated for this report. OWLv2 and the VLM scored {n_images} stored images again
([scripts/check_eval.py](../scripts/check_eval.py)), and the report uses {n_used} of them, the
sets below. The other {n_unused} are the {n_dropped} generated bears and pandas that the runs'
check had dropped, and {n_other} D_dev photos of other animals. The scores give back v1's
recorded decision for {agree} of the {n_gen_looks} generated look-alikes.

## The images

| set | images | what is in them |
|---|---|---|
{images}

Each bear and panda image is checked {n_as} times, once as each of these animals:
{catch_as}. A look-alike request that came out as a bear or a panda should be dropped.

## Results

{header}
|---|---|---|---|---|---|
{table}

- **The subject was the main problem.** The Claude Code runs asked for mixed sets as “animal”
  or “look-alike animal”, so OWLv2 looked for an animal against bear and giant panda. Named
  per image, the same v1 rule keeps most of them.
- **OWLv2 alone mixes up some animals.** With the animal named, it still calls red pandas,
  wolverines, ruffed lemurs and honey badgers bears or giant pandas. v2 asks the VLM about
  those images and drops only these:
{v2_drops}
- **On correctly labelled photos, v2 lets the same bears and pandas through as v1:**
  {n_same} photo-and-animal pairs on {n_same_photos} photos, {same_as_v1}. On them OWLv2 scores
  the requested animal above bear and giant panda, so neither version asks further:
{same_list}
- **Two photos labelled panda show a toy or a costume.** Both versions keep them as a teddy
  bear. The label review of D_dev drops toys and costumes; D_val's labels were not reviewed.
{toy_list}
- **Three photos carry a wrong Open Images label.** The VLM sees no bear or panda in them, so
  v2 keeps them as look-alikes in {wrong_v2} pairs (v1 in {wrong_v1}):
{wrong_list}
- **Images without their animal are still dropped.** Of q1's {q1_n} look-alikes, v2 drops
  {q1_nf} as not found and keeps {q1_kept}, a red panda. With v2 the tool also refuses a caption
  that does not name its animal, before any image is generated.

## Retrained with the look-alikes v2 keeps

The four Claude Code runs' submitted image sets, with every look-alike v1 dropped and v2 keeps
added back, trained again as for the README's table: training seed 0, data seeds 0-2, scored on
D_test ([scripts/check_retrain.py](../scripts/check_retrain.py)). The agents chose these sets
with v1, so this measures the check, not what an agent would do with v2.

{retrain}

## The Claude Code look-alikes by animal

| animal (from the caption) | generated | kept by v1 (as run) | kept by v2 |
|---|---|---|---|
{by_animal}
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=["score", "report"])
    a = p.parse_args()
    {"score": step_score, "report": step_report}[a.step]()


if __name__ == "__main__":
    main()
