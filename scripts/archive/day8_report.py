"""Day 8: D_test2, the targeting test, data seeds and replay (scripts/archive/night4_queue.sh).

1. D_test2 (scripts/test2_build.py): 2853 unused train2017 images with a target (1393 / 1470 /
   626 objects) + 10000 without, 6-20 times the objects of D_test. Does it rank the models like
   D_test, and are the training-seed ranges smaller on it?
2. The headline comparisons again on D_test2: the static pool against the real-only baseline on
   three data seeds, each agent against a random sample of the pool of the same size.
3. The targeting test: on top of the static pool, the 82 images Claude Code aimed at the pool
   model's failures (v3) against 78 template-prompt images in the same modes and nearly the same
   mix (scripts/archive/untargeted_pool.py), each on train seeds 0-2 and data seeds 0-2.
4. Forgetting: baselines with 6x and 15x replay instead of 2x, and the pool on each.

Gains are target-mean AP50-95 over the real-only baseline with the same real images, in points.

Usage: uv run python scripts/archive/day8_report.py
Output: reports/day8.md
"""

from __future__ import annotations

import json

import duckdb

from agentic_synth.config import DB_PATH, REPORTS_DIR
from agentic_synth.data.splits import TARGETS

SPLITS = ("dev", "dev_neg5000", "test", "test2")
HEAD = "| | D_dev | D_dev + 5000 neg. | D_test | D_test2 |"
NAMED = {"all_s0": "synth_n20_s0_a2bf57", "claude_final": "synth_n20_s0_e2a6ab",
         "static_57": "synth_n20_s0_ad19aa", "v3": "synth_n20_s0_4a86f0",
         "qwen_1": "synth_n20_s0_58291d", "qwen_2": "synth_n20_s0_2222da"}  # fmt: skip
TRAIN_SEEDS = {  # label -> tags (or names) of the same images trained with train seeds 0, 1, 2
    "static pool (136)": ("all_s0", "all_s0_t1", "all_s0_t2"),
    "pool + v3's 82 (218)": ("v3", "v3_t1", "v3_t2"),
    "pool + 78 template images (214)": ("untargeted_t0", "untargeted_t1", "untargeted_t2"),
    "Claude Code's 57": ("claude_final", "claude_final_t1", "claude_final_t2"),
    "random 57 of the pool": ("static_57", "static_57_t1", "static_57_t2"),
}
DATA_SEEDS = {  # label -> tags on data seeds 0, 1, 2 (train seed 0)
    "static pool (136)": ("all_s0", "all_s1", "all_s2"),
    "pool + v3's 82 (218)": ("v3", "v3_d1", "v3_d2"),
    "pool + 78 template images (214)": ("untargeted_t0", "untargeted_d1", "untargeted_d2"),
}
AGENTS = (
    ("Qwen3.5-9B", "qwen_1", ("static_48",)),
    ("Qwen3.5-9B + playbook", "qwen_2", ("static_32",)),
    ("Claude Code (57)", "claude_final", ("static_57", "static_57_s1", "static_57_s2")),
)
REPLAY = ((2, "baseline_r2_n20_s0", "all_s0"), (6, "baseline_rp6_n20_s0", "all_s0_rp6"),
          (15, "baseline_rp15_n20_s0", "all_s0_rp15"))  # fmt: skip
BASE_OTHER = 18.1  # the base detector on D_test's 77 other classes (reports/baseline.md)
AP = """
SELECT class_name, ap50_95 FROM det_ap
WHERE name = $name AND split = $split
  AND run_id = (SELECT max(run_id) FROM det_ap WHERE name = $name AND split = $split)
"""


def ranks(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):  # average ranks for ties
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    return cov / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5


def pts(v: float | None) -> str:
    return "-" if v is None else f"{v:+.1f}"


def spread(v: list[float]) -> str:
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    if len(v) == 1:
        return pts(v[0])
    return f"{sum(v) / len(v):+.1f} ({min(v):+.1f} to {max(v):+.1f})"


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    cache: dict[tuple[str, str], dict[str, float]] = {}

    def ap(name: str, split: str) -> dict[str, float]:
        if (name, split) not in cache:
            cache[name, split] = dict(con.execute(AP, {"name": name, "split": split}).fetchall())
        return cache[name, split]

    def mean(name: str, split: str, classes=TARGETS) -> float | None:
        a = ap(name, split)
        if not a or any(c not in a for c in classes):
            return None
        return sum(a[c] for c in classes) / len(classes)

    def other(name: str, split: str) -> float | None:
        a = ap(name, split)
        o = [v for k, v in a.items() if k not in TARGETS]
        return sum(o) / len(o) if o else None

    names, ref = dict(NAMED), {}
    rows = con.execute(
        "SELECT config->>'name', config FROM runs WHERE kind = 'det_synth' ORDER BY started_at"
    ).fetchall()
    for name, cfg in rows:
        cfg = json.loads(cfg) if isinstance(cfg, str) else cfg
        if cfg.get("tag"):
            names[cfg["tag"]] = name
        n, s = cfg["n_shot"], cfg["seed"]
        ref[name] = cfg["reference"] if cfg.get("ft") else f"baseline_r2_n{n}_s{s}"

    def gain(model: str, split: str, cls: str | None = None) -> float | None:
        classes = (cls,) if cls else TARGETS
        m, b = mean(model, split, classes), mean(ref[model], split, classes)
        return None if m is None or b is None else 100 * (m - b)

    def g(tag: str, split: str, cls: str | None = None) -> float | None:
        return gain(names[tag], split, cls) if tag in names else None

    test2 = json.loads((DB_PATH.parent.parent / "data/yolo/test2.json").read_text())
    lines = [
        "# Day 8: D_test2, the targeting test, data seeds and replay",
        "",
        "Target-mean AP50-95 gain over the real-only baseline with the same real images, "
        "in points; mean (range) over three trainings where there are three. D_test2: "
        f"{test2['target_images']} unused train2017 images with a target ("
        + ", ".join(f"{c} {k}" for c, k in test2["instances"].items())
        + f" objects) + {test2['negatives']} without; D_test (val2017) has 101 / 75 / 60.",
        "",
    ]

    # 1. agreement over every synthetic model with D_test and D_test2 numbers
    models = [
        m
        for m, r in ref.items()
        if r.startswith("baseline_r2")
        and gain(m, "test") is not None
        and gain(m, "test2") is not None
    ]
    lines += [
        "## 1. Does D_test2 rank the models like the other splits?",
        "",
        f"Spearman rank correlation of the gains over {len(models)} synthetic-data models "
        "(N = 20, 50, 100; every one with D_test numbers), and the mean absolute difference.",
        "",
        "| split | vs D_test2: Spearman | mean abs. difference | vs D_test: Spearman |",
        "|---|---|---|---|",
    ]
    t2 = [gain(m, "test2") for m in models]
    for s in ("dev", "dev_neg5000", "test"):
        sub = [m for m in models if gain(m, s) is not None]
        a = [gain(m, s) for m in sub]
        b = [gain(m, "test2") for m in sub]
        c = [gain(m, "test") for m in sub]
        mad = sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)
        vs_test = f"{spearman(a, c):.2f}" if s != "test" else "-"
        lines.append(f"| {s} ({len(sub)}) | {spearman(a, b):.2f} | {mad:.1f} | {vs_test} |")
    lines += ["", "| model | D_test | D_test2 |", "|---|---|---|"]
    tag_of = {v: k for k, v in names.items()}
    for m, v in sorted(zip(models, t2, strict=True), key=lambda x: -x[1]):
        lines.append(f"| {tag_of.get(m, m)} | {pts(gain(m, 'test'))} | {pts(v)} |")

    lines += [
        "",
        "Real-only baselines, target mean AP50-95 (%):",
        "",
        "| N | seed | D_dev | D_test | D_test2 | " + " | ".join(TARGETS) + " (D_test2) |",
        "|---|---|---|---|---|" + "---|" * len(TARGETS),
    ]
    for n in (20, 50, 100):
        for s in (0, 1, 2):
            b = f"baseline_r2_n{n}_s{s}"
            a2 = ap(b, "test2")
            lines.append(
                f"| {n} | {s} | "
                + " | ".join(
                    "-" if mean(b, sp) is None else f"{100 * mean(b, sp):.1f}"
                    for sp in ("dev", "test", "test2")
                )
                + " | "
                + " | ".join(f"{100 * a2[c]:.1f}" for c in TARGETS)
                + " |"
            )

    # 2. noise: train-seed ranges per split
    lines += [
        "",
        "## 2. Training seeds: the same images, three trainings",
        "",
        HEAD,
        "|---|---|---|---|---|",
    ]
    for label, tags in TRAIN_SEEDS.items():
        lines.append(
            f"| {label} | " + " | ".join(spread([g(t, s) for t in tags]) for s in SPLITS) + " |"
        )
    lines += ["", "Range width (max - min) in points:", "", HEAD, "|---|---|---|---|---|"]
    for label, tags in TRAIN_SEEDS.items():
        cells = []
        for s in SPLITS:
            v = [x for x in (g(t, s) for t in tags) if x is not None]
            cells.append(f"{max(v) - min(v):.1f}" if len(v) > 1 else "-")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    # 3. headline comparisons
    lines += [
        "",
        "## 3. The headline comparisons on D_test2",
        "",
        "Data seeds 0, 1, 2 (different real images; each against its own baseline):",
        "",
        HEAD,
        "|---|---|---|---|---|",
    ]
    for label, tags in DATA_SEEDS.items():
        lines.append(
            f"| {label} | " + " | ".join(spread([g(t, s) for t in tags]) for s in SPLITS) + " |"
        )
    lines += [
        "",
        "N = 50 and 100 (data seed 0, the 136 pool images):",
        "",
        HEAD,
        "|---|---|---|---|---|",
    ]
    for t in ("all_n50", "all_n100"):
        lines.append(f"| {t} | " + " | ".join(pts(g(t, s)) for s in SPLITS) + " |")
    lines += [
        "",
        "Each agent's final images against random samples of the pool of the same size "
        "(Claude Code: train seeds 0-2 against samples 0-2):",
        "",
        "| agent | split | agent | random sample | difference |",
        "|---|---|---|---|---|",
    ]
    for label, tag, static in AGENTS:
        mine = [tag] + ([f"{tag}_t1", f"{tag}_t2"] if tag == "claude_final" else [])
        for s in SPLITS:
            a = [x for x in (g(t, s) for t in mine) if x is not None]
            b = [x for x in (g(t, s) for t in static) if x is not None]
            if a and b:
                d = sum(a) / len(a) - sum(b) / len(b)
                lines.append(f"| {label} | {s} | {spread(a)} | {spread(b)} | {d:+.1f} |")
    lines += [
        "",
        "Judge on and off, generation modes (N = 20, data seed 0, train seed 0):",
        "",
        HEAD,
        "|---|---|---|---|---|",
    ]
    for t in ("all_s0", "unjudged", "mode_free", "mode_layout", "mode_insert",
              "pool_plus_claude"):  # fmt: skip
        lines.append(f"| {t} | " + " | ".join(pts(g(t, s)) for s in SPLITS) + " |")

    # 4. targeting test, per class
    lines += [
        "",
        "## 4. The targeting test",
        "",
        "v3 aimed its 82 images at the pool model's failures: parking meter 32 and stop "
        "sign 26 (free), fire hydrant 24 (layout). The control: template prompts in the "
        "same modes, judged, then as many per class as v3 had passed (parking meter had "
        "only 28, so 78 images). Per class, mean over train seeds 0-2 (data seed 0):",
        "",
        "| class | split | static pool | + v3's 82 | + 78 template |",
        "|---|---|---|---|---|",
    ]
    groups = [
        TRAIN_SEEDS[k]
        for k in ("static pool (136)", "pool + v3's 82 (218)", "pool + 78 template images (214)")
    ]
    for c in TARGETS:
        for s in SPLITS:
            lines.append(
                f"| {c} | {s} | "
                + " | ".join(spread([g(t, s, c) for t in tags]) for tags in groups)
                + " |"
            )
    lines += [
        "",
        "All five trainings of each (train seeds 0-2 and data seeds 1-2):",
        "",
        HEAD,
        "|---|---|---|---|---|",
    ]
    for label in DATA_SEEDS:
        tags = sorted(set(TRAIN_SEEDS[label]) | set(DATA_SEEDS[label]))
        lines.append(
            f"| {label} ({len(tags)}) | "
            + " | ".join(spread([g(t, s) for t in tags]) for s in SPLITS)
            + " |"
        )

    # 5. replay
    lines += [
        "",
        "## 5. Forgetting: more replay",
        "",
        "Every training takes 1000 optimizer steps, so more replay means fewer passes over "
        "the 60 real images. Other 77 = mean AP50-95 (%) of the 77 non-target classes on "
        "D_test (val2017, every class labelled). Target means in %.",
        "",
        "Drop = D_dev minus D_dev + 5000 negatives: what the false alarms on images "
        "without a target cost.",
        "",
        "| replay | model | images | D_dev | D_dev + 5000 neg. | drop | D_test | D_test2 | "
        "other 77 (D_test) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    n_img = dict(con.execute("SELECT name, train_images FROM det_runs").fetchall())
    lines.append(f"| - | base detector (77 classes) | - | - | - | - | - | - | {BASE_OTHER} |")
    for f, b, t in REPLAY:
        for label, m in ((f"real + {f}x replay", b), ("+ the 136 pool images", names.get(t))):
            if m is None:
                continue
            cells = ["-" if mean(m, s) is None else f"{100 * mean(m, s):.1f}" for s in SPLITS]
            cells.insert(2, f"{100 * (mean(m, 'dev') - mean(m, 'dev_neg5000')):.1f}")
            o = other(m, "test")
            lines.append(
                f"| {f}x | {label} | {n_img.get(m, '-')} | "
                + " | ".join(cells)
                + f" | {'-' if o is None else f'{100 * o:.1f}'} |"
            )
    lines += [
        "",
        "Gain of the pool over the baseline with the same replay:",
        "",
        HEAD,
        "|---|---|---|---|---|",
    ]
    for f, _, t in REPLAY:
        lines.append(f"| {f}x replay | " + " | ".join(pts(g(t, s)) for s in SPLITS) + " |")

    (REPORTS_DIR / "day8.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
