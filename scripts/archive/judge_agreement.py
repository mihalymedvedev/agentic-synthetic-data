"""Day 4: how well does the judge agree with a person, and where should its threshold be?

Inputs, all in the folder: labels.json (pseudo_label), judge.json (judge_images), human.json
(scripts/judge_review.py) and, if there, judge_v1.json (the first judge's results). Only images
that were kept, judged and labelled by the person count.
- the current rule (score >= the judge's THRESHOLD and box agreement) against the person:
  accuracy, precision, recall, Cohen's kappa;
- the first and the current judge, on every image and on the images
  scripts/archive/judge_probe.py held out while it chose the current judge's checks;
- a sweep of the score threshold, with and without the box-agreement rule;
- ROC AUC of every single check, to see which one carries the signal;
- a per class x mode table straight from DuckDB (SQL), and a sheet of the disagreements.

Usage: uv run python scripts/archive/judge_agreement.py runs/gen/judge_pool
Output: reports/judge_agreement.md and reports/judge_agreement.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from judge_probe import TEST_EVERY, split  # noqa: E402

from agentic_synth import db  # noqa: E402
from agentic_synth.config import DB_PATH, REPORTS_DIR  # noqa: E402
from agentic_synth.data.splits import TARGETS  # noqa: E402
from agentic_synth.metrics import auc, scores  # noqa: E402
from agentic_synth.tools import judge as jd  # noqa: E402

THRESHOLDS = [round(0.05 * k, 2) for k in range(1, 20)]
SIGNALS = ("score", *jd.PARTS, "iou_ground")

SQL = """
WITH j AS (
    SELECT * FROM judge_scores
    WHERE folder = $folder
      AND run_id = (SELECT max(run_id) FROM judge_scores WHERE folder = $folder)
)
SELECT h.class_name, h.mode, count(*) AS n,
       avg(CASE WHEN h.verdict = 'good' THEN 1 ELSE 0 END) AS human_good,
       avg(CASE WHEN j.passed THEN 1 ELSE 0 END) AS judge_pass,
       avg(CASE WHEN j.passed = (h.verdict = 'good') THEN 1 ELSE 0 END) AS agree
FROM human_labels h JOIN j USING (image_id)
WHERE h.folder = $folder
GROUP BY ALL ORDER BY ALL
"""


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def sheet(rows: list[dict], labels: dict[str, dict], path: Path, tile: int = 260) -> None:
    cols = 6
    out = Image.new("RGB", (cols * tile, max(1, -(-len(rows) // cols)) * (tile + 30)), "white")
    d = ImageDraw.Draw(out)
    for k, r in enumerate(rows):
        lab = labels[r["image_id"]]
        img = Image.open(lab["path"]).convert("RGB")
        s = tile / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)))
        draw = ImageDraw.Draw(img)
        for b in lab["boxes"]:
            if b["class_name"] in TARGETS:
                draw.rectangle([v * s for v in b["box"]], outline=(255, 210, 0), width=3)
        x, y = (k % cols) * tile, (k // cols) * (tile + 30)
        out.paste(img, (x, y))
        verdict = "pass" if r["passed"] else f"fail ({r['weakest']})"
        d.text((x + 4, y + tile + 2), f"judge {r['score']:.2f} {verdict}", fill="black")
        d.text((x + 4, y + tile + 15), f"human {r['human']} {r['reason'] or ''}", fill=(90, 90, 90))
    out.save(path, quality=85)


def versions(folder: Path, labels: dict, human: dict, judged: dict) -> list[str]:
    """The first and the current judge against the person, on every image and on the images
    scripts/archive/judge_probe.py held out while it chose the current judge's checks."""
    part = split(labels, human)
    v1_path = folder / "judge_v1.json"
    v1 = {j["image_id"]: j for j in json.loads(v1_path.read_text())} if v1_path.exists() else {}
    out = [
        "## The judge's versions",
        "",
        "| judge | images | precision | recall | Cohen's kappa |",
        "|---|---|---|---|---|",
    ]
    for name, judge, held_out in (
        ("v1, the first judge (`judge_v1.json`)", v1, False),
        ("v2, the current judge (`judge.json`)", judged, False),
        ("v2, the current judge", judged, True),
    ):
        ids = [i for i in human if i in judge and (not held_out or part[i] == "test")]
        if not ids:
            continue
        s = scores([judge[i]["passed"] for i in ids], [human[i]["verdict"] == "good" for i in ids])
        where = f"the {len(ids)} held out by judge_probe.py" if held_out else f"all {len(ids)}"
        out.append(
            f"| {name} | {where} | {pct(s['precision'])} | {pct(s['recall'])} | {s['kappa']:.2f} |"
        )
    return out + [
        "",
        f"The current judge's checks and threshold were chosen on the other images (every "
        f"{TEST_EVERY}rd image of each class and mode was held out). reports/judge_probe.md "
        "scores those checks on the same held-out images from the first judge's answers and the "
        "probe's own answers to the new questions, so its numbers differ a little: the current "
        "judge asked every question again.",
        "",
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder", type=Path)
    p.add_argument("--db", type=Path, default=DB_PATH, help="DuckDB file (default: the project's)")
    p.add_argument("--out", type=Path, default=REPORTS_DIR)
    args = p.parse_args()
    folder = args.folder
    labels = {d["image_id"]: d for d in json.loads((folder / "labels.json").read_text())}
    judged = {j["image_id"]: j for j in json.loads((folder / "judge.json").read_text())}
    human = json.loads((folder / "human.json").read_text())
    rows = [
        judged[i] | {"human": h["verdict"], "reason": h["reason"], "mode": h["mode"]}
        for i, h in human.items()
        if i in judged
    ]
    truth = [r["human"] == "good" for r in rows]
    n, n_good = len(rows), sum(truth)

    con = db.connect(args.db)
    db.replace_human_labels(con, str(folder), human)
    by_cell = con.execute(SQL, {"folder": str(folder)}).fetchall()

    cur = scores([r["passed"] for r in rows], truth)
    lines = [
        f"# Judge vs. human: `{folder}`",
        "",
        f"{n} images that pseudo_label kept and a person labelled; {n_good} good "
        f"({pct(n_good / n)}).",
        "",
        f"## Current rule (score >= {jd.THRESHOLD} and box agreement)",
        "",
        "| accuracy | precision | recall | Cohen's kappa | judge pass, human good | "
        "pass, bad | fail, good | fail, bad |",
        "|---|---|---|---|---|---|---|---|",
        f"| {pct(cur['accuracy'])} | {pct(cur['precision'])} | {pct(cur['recall'])} | "
        f"{cur['kappa']:.2f} | {cur['tp']} | {cur['fp']} | {cur['fn']} | {cur['tn']} |",
        "",
        "Precision: share of passed images a person calls good (how clean the training "
        "data is). Recall: share of good images that pass (how much is thrown away).",
        "",
        *versions(folder, labels, human, judged),
        "## Threshold sweep",
        "",
        "| threshold | with box agreement: precision | recall | kappa | "
        "score only: precision | recall | kappa |",
        "|---|---|---|---|---|---|---|",
    ]
    best = None
    for t in THRESHOLDS:
        a = scores([r["score"] >= t and r["ground_ok"] for r in rows], truth)
        b = scores([r["score"] >= t for r in rows], truth)
        if best is None or a["kappa"] > best[1]["kappa"]:
            best = (t, a)
        cells = [
            pct(a["precision"]),
            pct(a["recall"]),
            f"{a['kappa']:.2f}",
            pct(b["precision"]),
            pct(b["recall"]),
            f"{b['kappa']:.2f}",
        ]
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    t, a = best
    lines += [
        "",
        f"Best kappa with box agreement: {a['kappa']:.2f} at threshold {t} "
        f"(precision {pct(a['precision'])}, recall {pct(a['recall'])}).",
        "",
    ]

    lines += [
        "## Which check carries the signal (ROC AUC against the person)",
        "",
        "| signal | AUC | images |",
        "|---|---|---|",
    ]
    for sig in SIGNALS:
        sel = [
            (r[sig], t)
            for r, t in zip(rows, truth, strict=True)
            if not (sig == "p_extra" and r["class_name"] not in jd.EXTRA_CLASSES)
        ]
        val = auc([s for s, _ in sel], [t for _, t in sel])
        lines.append(f"| {sig} | {val:.2f} | {len(sel)} |")
    lines += [
        "",
        "## Per class and mode (SQL on DuckDB)",
        "",
        "```sql",
        SQL.strip(),
        "```",
        "",
        "| class | mode | images | human: good | judge: pass | agree |",
        "|---|---|---|---|---|---|",
    ]
    for cls, mode, k, hg, jp, ag in by_cell:
        lines.append(f"| {cls} | {mode} | {k} | {pct(hg)} | {pct(jp)} | {pct(ag)} |")

    reasons: dict[str, int] = {}
    for r in rows:
        if r["human"] == "bad":
            reasons[r["reason"] or "-"] = reasons.get(r["reason"] or "-", 0) + 1
    top = sorted(reasons.items(), key=lambda kv: -kv[1])
    lines += ["", "Why the person rejected images: " + ", ".join(f"{k} {v}" for k, v in top)]

    wrong = [r for r in rows if r["passed"] != (r["human"] == "good")]
    wrong.sort(key=lambda r: (r["passed"], -r["score"]))
    sheet(wrong, labels, args.out / "judge_agreement.jpg")
    lines += [
        "",
        f"Disagreements ({len(wrong)}): `reports/judge_agreement.jpg` (caption: "
        "judge score and verdict, then the person's verdict and reason).",
    ]
    (args.out / "judge_agreement.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
