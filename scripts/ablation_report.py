"""Day 7: the ablation report, straight from DuckDB (SQL), with three charts.

Every synthetic-data training (runs.kind = 'det_synth', a tag in runs.config) next to the
baseline with the same real images (N, seed): per-class D_dev AP50-95 and the mean over the
three targets, plus the 77 other classes (forgetting). Then: seeds, judge on/off, synthetic
share, generation mode (AP and AP per GPU hour of generation), N, and the agents against the
static recipe. D_test numbers are added for the models scripts/test_eval.py measured.

Usage: uv run python scripts/ablation_report.py
Output: reports/ablations.md, reports/ablation_n.png, reports/ablation_share.png,
        reports/ablation_mode.png, reports/ablation_agents.png
"""

from __future__ import annotations

import json

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from agentic_synth.config import DB_PATH, REPO_ROOT, REPORTS_DIR  # noqa: E402
from agentic_synth.data.splits import TARGETS  # noqa: E402

# dataviz reference palette (light): series 1 for "+ synthetic", muted ink for the baseline
BLUE, GRAY, INK, INK2 = "#2a78d6", "#898781", "#0b0b0b", "#52514e"
GRID, SURFACE, AXIS = "#e1e0d9", "#fcfcfb", "#c3c2b7"
POOL = "runs/gen/judge_pool"
UNTAGGED = {"synth_n20_s0_a2bf57": "all_s0", "synth_n20_s0_58291d": "qwen_1",
            "synth_n20_s0_741fb3": "qwen_2_round1", "synth_n20_s0_2222da": "qwen_2",
            "synth_n20_s0_364b3e": "claude_round1", "synth_n20_s0_6e2668": "claude_round2",
            "synth_n20_s0_e2a6ab": "claude_final", "synth_n20_s0_b31c40": "claude_v3_t1",
            "synth_n20_s0_4a86f0": "claude_v3", "synth_n20_s0_e1eae3": "claude_v3_t3"}  # fmt: skip
# each planner's final model and the static images it is compared with: a random sample of the
# pool with the same number of judged images, or (v3, which started from it) the whole pool plus
# about as many template-prompt images in v3's modes and class mix
# (scripts/archive/untargeted_pool.py)
AGENTS = (
    ("Qwen3.5-9B, local", "qwen_1", "static_48"),
    ("Qwen3.5-9B + playbook", "qwen_2", "static_32"),
    ("Claude Code, Opus 5.5", "claude_final", "static_57"),
    ("Claude Code on top of the pool", "claude_v3", "untargeted_t0"),
)
# retrainings of the same images with other training seeds (static_57: also other samples)
REPEATS = {"claude_final": ("claude_final_t1", "claude_final_t2"),
           "static_57": ("static_57_t1", "static_57_t2", "static_57_s1", "static_57_s2"),
           "all_s0": ("all_s0_t1", "all_s0_t2"), "claude_v3": ("v3_t1", "v3_t2"),
           "untargeted_t0": ("untargeted_t1", "untargeted_t2")}  # fmt: skip
AGENT_SPLITS = (("dev", "D_dev"), ("dev_neg5000", "D_dev + 5000 negatives"),
                ("test", "D_test"), ("test2", "D_test2"))  # fmt: skip
TEST_SPLITS = (
    ("test", "D_test (COCO val2017)"),
    ("test2", "D_test2 (unused train2017 images, scripts/test2_build.py)"),
)

RUNS = """
SELECT r.config->>'name' AS name, coalesce(r.config->>'tag', '') AS tag,
       (r.config->>'n_shot')::INT AS n, (r.config->>'seed')::INT AS seed,
       (r.config->>'n_synth')::INT AS n_synth, (r.config->>'synth_share')::DOUBLE AS share,
       (r.config->>'judged_only')::BOOLEAN AS judged
FROM runs r WHERE r.kind = 'det_synth' ORDER BY r.started_at
"""
AP = """
SELECT class_name, ap50_95 FROM det_ap
WHERE name = $name AND split = $split
  AND run_id = (SELECT max(run_id) FROM det_ap WHERE name = $name AND split = $split)
"""
GEN = """
SELECT mode, avg(gen_s) AS s_per_image, count(*) AS n
FROM gen_images WHERE path LIKE '%judge_pool%' GROUP BY mode
"""


def ap(con, name: str, split: str = "dev") -> dict[str, float]:
    return dict(con.execute(AP, {"name": name, "split": split}).fetchall())


def summary(a: dict[str, float]) -> dict[str, float]:
    other = [v for k, v in a.items() if k not in TARGETS]
    return {t: a.get(t, float("nan")) for t in TARGETS} | {
        "mean": sum(a.get(t, 0.0) for t in TARGETS) / len(TARGETS),
        "other": sum(other) / len(other) if other else float("nan"),
    }


def style(ax, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def save(fig, name: str) -> None:
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / name, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    runs = [
        dict(zip(("name", "tag", "n", "seed", "n_synth", "share", "judged"), r, strict=True))
        for r in con.execute(RUNS).fetchall()
    ]
    rows = []
    for r in runs:
        r["tag"] = r["tag"] or UNTAGGED.get(r["name"], r["name"])
        a = ap(con, r["name"])
        if not a:
            continue
        base = ap(con, f"baseline_r2_n{r['n']}_s{r['seed']}")
        rows.append(r | {"ap": summary(a), "base": summary(base)})
    by = {r["tag"]: r for r in rows}
    seeds = {}
    for n in (20, 50, 100):
        seeds[n] = [summary(ap(con, f"baseline_r2_n{n}_s{s}")) for s in (0, 1, 2)]

    def pts(x: float) -> str:
        return f"{100 * x:+.1f}"

    lines = [
        "# Ablations: synthetic data on the few-shot detector",
        "",
        "D_dev AP50-95 (COCO), every run fine-tuned from the same base weights with the same "
        "recipe and 1000 steps; the baseline has the same real images (N per class, data "
        "seed) and no synthetic ones. Synthetic images: the day-4 pool "
        "(`runs/gen/judge_pool`, 243 template-prompt images, 81 per mode), 136 passed the "
        "judge (judge v2). "
        "Differences are in AP points (x100).",
        "",
        "Baseline noise: the spread (max - min) of the baseline's target mean over three data "
        "seeds is "
        + ", ".join(
            f"{100 * (max(s['mean'] for s in v) - min(s['mean'] for s in v)):.1f} at N = {n}"
            for n, v in seeds.items()
        )
        + ".",
        "",
        "## All runs",
        "",
        "| run | N | seed | synthetic | share | fire hydrant | stop sign | parking meter | "
        "target mean | vs baseline | other 77 classes (baseline) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        a, b = r["ap"], r["base"]
        cells = [f"{a[t]:.3f} ({pts(a[t] - b[t])})" for t in TARGETS]
        lines.append(
            f"| {r['tag']} | {r['n']} | {r['seed']} | {r['n_synth']} | {r['share']:.2f} "
            f"| {' | '.join(cells)} | {a['mean']:.3f} | **{pts(a['mean'] - b['mean'])}** "
            f"| {a['other']:.3f} ({b['other']:.3f}) |"
        )

    s3 = [by[t] for t in ("all_s0", "all_s1", "all_s2") if t in by]
    gains = [r["ap"]["mean"] - r["base"]["mean"] for r in s3]
    fh = [r["ap"]["fire hydrant"] - r["base"]["fire hydrant"] for r in s3]
    lines += [
        "",
        "## Findings",
        "",
        f"- **Seeds (N = 20, all 136 judged images):** target mean "
        f"{', '.join(pts(g) for g in gains)} over the baseline of the same seed (mean "
        f"{pts(sum(gains) / len(gains))}); fire hydrant {', '.join(pts(g) for g in fh)}. "
        "The gain holds on all three seeds.",
    ]
    if "unjudged" in by:
        u, j = by["unjudged"], by["all_s0"]
        lines.append(
            f"- **Judge off** (all {u['n_synth']} kept images): {u['ap']['mean']:.3f} vs "
            f"{j['ap']['mean']:.3f} with the judge ({j['n_synth']} images): no gain from "
            "filtering on this pool; the 51 extra images outweigh their "
            "noise."
        )
    share_tags = [t for t in ("share_0.1", "share_0.3", "share_0.5", "all_s0") if t in by]
    lines.append(
        "- **Synthetic share** (N = 20, seed 0): "
        + ", ".join(f"{by[t]['share']:.2f} -> {by[t]['ap']['mean']:.3f}" for t in share_tags)
        + f" (baseline {by['all_s0']['base']['mean']:.3f}). More synthetic images helped up to "
        "the largest share tried; the share and the image count grow together here."
    )
    gen = {m: (s, n) for m, s, n in con.execute(GEN).fetchall()}
    passed = {}
    for d in json.loads((REPO_ROOT / POOL / "judge.json").read_text()):
        mode = d["image_id"].split("_")[-3]
        passed[mode] = passed.get(mode, 0) + bool(d["passed"])
    mode_rows = []
    for m in ("free", "layout", "insert"):
        r = by.get(f"mode_{m}")
        if r is None:
            continue
        s, n = gen[m]
        per_passed = s * n / passed[m]  # generation seconds per image that passes the judge
        hours = r["n_synth"] * per_passed / 3600
        gain = r["ap"]["mean"] - r["base"]["mean"]
        mode_rows.append((m, gain, hours, gain / hours, s, passed[m] / n))
    lines += [
        "",
        "## Generation mode (26 judged images each, N = 20, seed 0)",
        "",
        "| mode | s / image | pass rate | GPU min for 26 passed | target mean gain | "
        "gain per GPU hour |",
        "|---|---|---|---|---|---|",
    ]
    for m, gain, hours, per_h, s, rate in mode_rows:
        lines.append(
            f"| {m} | {s:.0f} | {100 * rate:.0f}% | {60 * hours:.0f} | {pts(gain)} | {pts(per_h)} |"
        )
    lines += [
        "",
        "Generation time only (pseudo_label and judge add about 10 s per image in every "
        "mode). The class mix differs by mode, as the judge passes different shares.",
        "",
    ]
    if "all_n50" in by and "all_n100" in by:
        lines.append(
            "- **N:** with the same 136 images the gain is "
            + ", ".join(
                f"{pts(by[t]['ap']['mean'] - by[t]['base']['mean'])} at N = {by[t]['n']}"
                for t in ("all_s0", "all_n50", "all_n100")
            )
            + ": synthetic data helps most when real "
            "images are few."
        )

    def gain(r: dict, split: str) -> float | None:
        """Target-mean gain over the baseline with the same real images; None if not measured."""
        a = ap(con, r["name"], split)
        if not a:
            return None
        b = summary(ap(con, f"baseline_r2_n{r['n']}_s{r['seed']}", split))
        return summary(a)["mean"] - b["mean"]

    def spread(tag: str, split: str) -> tuple[float, float] | None:
        """Lowest and highest gain over a model and its retrainings; None without retrainings."""
        g = [gain(by[t], split) for t in (tag, *REPEATS.get(tag, ())) if t in by]
        g = [x for x in g if x is not None]
        return (min(g), max(g)) if len(g) > 1 else None

    agent_rows = []
    for label, at, st in AGENTS:
        if at in by and st in by:
            g = tuple(gain(by[t], s) for s, _ in AGENT_SPLITS for t in (at, st))
            rng = tuple(spread(t, s) for s, _ in AGENT_SPLITS for t in (at, st))
            n = by[at]["n_synth"]
            if at == "claude_v3":
                p = by["all_s0"]["n_synth"]
                n = f"{p} + {n - p} (static: + {by[st]['n_synth'] - p})"
            agent_rows.append((label, n, g, rng))
    if agent_rows:
        lines += [
            "",
            "## Agents vs the static recipe",
            "",
            "Each planner's final model (210 min, 120 generated images, 3 trainings) "
            "against the static images: a random sample of the pool with the same number "
            "of judged images, or, for the planner that started from the pool, the pool "
            "plus 78 template-prompt images in its modes and class mix. "
            "Target-mean gain over the baseline, AP points; in brackets the range over "
            "retrainings with training seeds 1 and 2 (and, for the sample of 57, two other "
            "samples).",
            "",
            "| planner | judged images | "
            + " | ".join(f"{lab}: {w}" for _, lab in AGENT_SPLITS for w in ("agent", "static"))
            + " |",
            "|---|---|" + "---|" * 2 * len(AGENT_SPLITS),
        ]
        for label, n, g, rng in agent_rows:
            cells = " | ".join(
                "-" if x is None else pts(x) + (f" ({pts(r[0])} to {pts(r[1])})" if r else "")
                for x, r in zip(g, rng, strict=True)
            )
            lines.append(f"| {label} | {n} | {cells} |")

    for split, title in TEST_SPLITS:
        test_rows = []
        for r in rows:
            t = ap(con, r["name"], split)
            if t:
                b = ap(con, f"baseline_r2_n{r['n']}_s{r['seed']}", split)
                test_rows.append((r, summary(t), summary(b)))
        if not test_rows:
            continue
        lines += [
            "",
            f"## {title}",
            "",
            "| run | N | seed | fire hydrant | stop sign | parking meter | target mean | "
            "vs baseline | other 77 classes (baseline) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r, a, b in test_rows:
            cells = [f"{a[t]:.3f} ({pts(a[t] - b[t])})" for t in TARGETS]
            lines.append(
                f"| {r['tag']} | {r['n']} | {r['seed']} | {' | '.join(cells)} | "
                f"{a['mean']:.3f} | **{pts(a['mean'] - b['mean'])}** | {a['other']:.3f} "
                f"({b['other']:.3f}) |"
            )
    lines += [
        "",
        "Charts: `reports/ablation_n.png`, `reports/ablation_share.png`, "
        "`reports/ablation_mode.png`, `reports/ablation_agents.png`.",
        "",
        "## SQL",
        "",
        "```sql",
        RUNS.strip(),
        "",
        AP.strip(),
        "```",
    ]
    (REPORTS_DIR / "ablations.md").write_text("\n".join(lines) + "\n")

    # chart 1: target mean vs N
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ns = [20, 50, 100]
    bmean = [seeds[n][0]["mean"] for n in ns]  # seed 0, the same real images as the blue line
    ax.fill_between(
        ns,
        [min(s["mean"] for s in seeds[n]) for n in ns],
        [max(s["mean"] for s in seeds[n]) for n in ns],
        color=GRAY,
        alpha=0.18,
        linewidth=0,
    )
    ax.plot(ns, bmean, color=GRAY, linewidth=2, marker="o", markersize=7)
    syn = [by[t] for t in ("all_s0", "all_n50", "all_n100") if t in by]
    ax.plot(
        [r["n"] for r in syn],
        [r["ap"]["mean"] for r in syn],
        color=BLUE,
        linewidth=2,
        marker="o",
        markersize=7,
    )
    for r in s3[1:]:
        ax.plot([20], [r["ap"]["mean"]], color=BLUE, marker="o", markersize=5, alpha=0.6)
    ax.annotate(
        "real + 136 synthetic (small dots: seeds 1, 2)",
        (50, syn[1]["ap"]["mean"]),
        xytext=(0, 10),
        ha="center",
        textcoords="offset points",
        color=INK,
        fontsize=9,
    )
    ax.annotate(
        "real only (band: 3 seeds)",
        (50, bmean[1]),
        xytext=(8, -16),
        textcoords="offset points",
        color=INK2,
        fontsize=9,
    )
    ax.set_xticks(ns)
    ax.set_xlim(12, 108)
    ax.set_xlabel("real images per class (N)", color=INK2, fontsize=9)
    style(ax, "D_dev AP50-95, mean of 3 classes")
    ax.set_title(
        "Synthetic data helps most when real images are few", loc="left", fontsize=11, color=INK
    )
    save(fig, "ablation_n.png")

    # chart 2: share
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    lo, hi = min(s["mean"] for s in seeds[20]), max(s["mean"] for s in seeds[20])
    ax.axhspan(lo, hi, color=GRAY, alpha=0.18, linewidth=0)
    ax.axhline(by["all_s0"]["base"]["mean"], color=GRAY, linewidth=1.5)
    ax.annotate(
        "baseline (band: 3 seeds)",
        (0.02, by["all_s0"]["base"]["mean"]),
        xytext=(0, 5),
        textcoords="offset points",
        color=INK2,
        fontsize=9,
    )
    xs = [0.0] + [by[t]["share"] for t in share_tags]
    ys = [by["all_s0"]["base"]["mean"]] + [by[t]["ap"]["mean"] for t in share_tags]
    ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=7)
    for t in share_tags:
        ax.annotate(
            f"{by[t]['n_synth']} img",
            (by[t]["share"], by[t]["ap"]["mean"]),
            xytext=(-34, 2) if t == "all_s0" else (-10, 8),
            textcoords="offset points",
            color=INK2,
            fontsize=8,
        )
    if "unjudged" in by:
        u = by["unjudged"]
        ax.plot(
            [u["share"]],
            [u["ap"]["mean"]],
            marker="D",
            markersize=7,
            color="white",
            markeredgecolor=BLUE,
            markeredgewidth=2,
            linestyle="none",
        )
        ax.annotate(
            "judge off\n(187 img)",
            (u["share"], u["ap"]["mean"]),
            xytext=(-22, -28),
            textcoords="offset points",
            color=INK,
            fontsize=9,
        )
    ax.set_xlabel("synthetic share of the target-class images", color=INK2, fontsize=9)
    style(ax, "D_dev AP50-95, mean of 3 classes")
    ax.set_title("N = 20: more synthetic images, higher AP", loc="left", fontsize=11, color=INK)
    save(fig, "ablation_share.png")

    # chart 3: modes, two panels (different units, no dual axis)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    names = [m for m, *_ in mode_rows]
    for axis, vals, label, fmt in (
        (a1, [100 * g for _, g, *_ in mode_rows], "AP gain (points)", "{:+.1f}"),
        (
            a2,
            [100 * p for *_, p, _, _ in mode_rows],
            "AP gain per GPU hour of generation",
            "{:+.1f}",
        ),
    ):
        bars = axis.barh(names, vals, color=BLUE, height=0.5)
        for b, v in zip(bars, vals, strict=True):
            axis.annotate(
                fmt.format(v),
                (b.get_width(), b.get_y() + b.get_height() / 2),
                xytext=(4, -3),
                textcoords="offset points",
                color=INK,
                fontsize=9,
            )
        axis.set_title(label, loc="left", fontsize=10, color=INK)
        axis.set_facecolor(SURFACE)
        for s in ("top", "right", "bottom"):
            axis.spines[s].set_visible(False)
        axis.spines["left"].set_color(AXIS)
        axis.tick_params(colors=INK2, labelsize=9, length=0)
        axis.set_xticks([])
        axis.set_xlim(0, max(vals) * 1.3)
    a1.invert_yaxis()
    fig.suptitle(
        "Generation mode, 26 judged images each (N = 20)", x=0.02, ha="left", fontsize=11, color=INK
    )
    save(fig, "ablation_mode.png")

    # chart 4: each planner vs the static images, one panel per evaluation split
    measured = [r for r in agent_rows if None not in r[2]]
    if measured:
        fig, panels = plt.subplots(1, len(AGENT_SPLITS), figsize=(12.8, 3.9), sharey=True)
        ys = list(range(len(measured)))
        vals = [100 * x for *_, g, _ in measured for x in g]
        vals += [100 * x for *_, rng in measured for r in rng if r for x in r]
        lo, hi = min(0.0, min(vals)), max(vals)
        pad = 0.3 * (hi - lo)
        for i, (axis, (_, title)) in enumerate(zip(panels, AGENT_SPLITS, strict=True)):
            for k, color, dy in ((2 * i, BLUE, -0.19), (2 * i + 1, GRAY, 0.19)):
                v = [100 * g[k] for *_, g, _ in measured]
                bars = axis.barh([y + dy for y in ys], v, color=color, height=0.34)
                for y, (*_, rng) in zip(ys, measured, strict=True):
                    r = rng[k]
                    if r:
                        axis.plot(
                            [100 * r[0], 100 * r[1]],
                            [y + dy] * 2,
                            color=INK,
                            linewidth=1.2,
                            solid_capstyle="butt",
                        )
                for b, x, (*_, rng) in zip(bars, v, measured, strict=True):
                    r = rng[k]
                    end = x if not r else max(x, 100 * r[1]) if x >= 0 else min(x, 100 * r[0])
                    axis.annotate(
                        f"{x:+.1f}",
                        (end, b.get_y() + b.get_height() / 2),
                        xytext=(4 if x >= 0 else -4, -3),
                        textcoords="offset points",
                        ha="left" if x >= 0 else "right",
                        color=INK,
                        fontsize=8,
                    )
            axis.axvline(0, color=AXIS, linewidth=1)
            axis.set_xlim(lo - (pad if lo < 0 else 0), hi + pad)
            axis.set_title(title, loc="left", fontsize=10, color=INK)
            axis.set_facecolor(SURFACE)
            for s in ("top", "right", "bottom", "left"):
                axis.spines[s].set_visible(False)
            axis.tick_params(colors=INK2, labelsize=9, length=0)
            axis.set_xticks([])
        panels[0].set_yticks(ys, [f"{lab}\n{n} images" for lab, n, *_ in measured])
        panels[0].invert_yaxis()
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GRAY)]
        handles.append(plt.Line2D([0], [0], color=INK, linewidth=1.2))
        fig.legend(
            handles,
            [
                "with the agent's images",
                "static images only (same-size sample; run 4: pool + template)",
                "range over retrainings",
            ],
            loc="lower center",
            ncol=3,
            frameon=False,
            fontsize=8,
            labelcolor=INK2,
        )
        fig.suptitle(
            "Agent vs static recipe: target-mean AP gain over real images only (points)",
            x=0.02,
            ha="left",
            fontsize=11,
            color=INK,
        )
        fig.patch.set_facecolor(SURFACE)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(REPORTS_DIR / "ablation_agents.png", dpi=160, facecolor=SURFACE)
        plt.close(fig)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
