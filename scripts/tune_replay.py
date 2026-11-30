"""A GIF replay of the training supervisor's session, drawn from its logs (no screen recording).

Each frame is one moment of the real session: the agent's tool calls with the hypotheses it
wrote (runs/tune/agent/*/spec.json), each run's D_dev curve as the worker logged it
(progress.jsonl), its final false-alarm rate against the limit, and the budget spent. The end
card has the held-out result from reports/tune.md's numbers (runs/tune/final).

Usage: uv run python scripts/tune_replay.py   -> reports/tune_replay.gif
"""

from __future__ import annotations

import io
import json
import textwrap

from agentic_synth.config import REPORTS_DIR, RUNS_DIR
from agentic_synth.tune import runner, space

BLUE, PALE, GRAY, INK, INK2 = "#2a78d6", "#9cc1ec", "#898781", "#0b0b0b", "#52514e"
GRID, SURFACE, AXIS, LIGHT = "#e1e0d9", "#fcfcfb", "#c3c2b7", "#d5d4cc"
W, H, DPI = 12.0, 6.75, 100
BUDGET = 8000


def dev_curve(run: runner.Run) -> list[tuple[int, float]]:
    return [(p["step"], p["mean"]) for p in run.progress() if p.get("kind") == "dev"]


def short(cfg: dict) -> str:
    d = space.diff(cfg)
    return ", ".join(f"{k}={v}" for k, v in d.items()) or "default recipe"


def held_out() -> dict[str, float] | None:
    """Mean D_test AP over data seeds 0-2: default (Experiment B's arm), agent, random."""
    out = {}
    d = [
        json.loads((RUNS_DIR / "bears" / f"bears_real50_neg_s{s}.json").read_text())["test"]
        for s in range(3)
    ]
    out["default"] = sum(50 * (x["bear"] + x["panda"]) for x in d) / 3
    for arm in ("agent", "random"):
        fs = [RUNS_DIR / "tune" / "final" / f"{arm}_d{s}" / "result.json" for s in range(3)]
        if not all(f.exists() for f in fs):
            return None
        out[arm] = sum(json.loads(f.read_text())["test"]["mean"] for f in fs) / 3
    return out


class Replay:
    def __init__(self) -> None:
        self.refs = [r for r in runner.Arm("reference").runs() if r.result]
        self.runs = [r for r in runner.Arm("agent").runs() if r.result]
        self.limit = runner.fa_limit()
        self.log: list[tuple[str, str]] = []  # (kind, text): kind = call | note | result
        self.frames: list[tuple[bytes, int]] = []

    def draw(
        self,
        current: runner.Run | None,
        upto: int | None,
        done: list[runner.Run],
        spent: int,
        ms: int,
        card: list[str] | None = None,
    ) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(W, H), dpi=DPI)
        fig.patch.set_facecolor(SURFACE)
        fig.text(
            0.03,
            0.94,
            "An agent, Opus 5.5, supervises a YOLO training through MCP tools",
            fontsize=17,
            color=INK,
            weight="bold",
        )
        fig.text(
            0.03,
            0.895,
            "Replay of the real 2.2-hour session, drawn from its logs: "
            "bear/panda detector, 8000-step budget, false-alarm limit "
            f"{self.limit:.1f}%",
            fontsize=11,
            color=INK2,
        )

        # left: the tool-call log, newest at the bottom
        y = 0.83
        lines: list[tuple[str, str]] = []
        for kind, text in self.log[-7:]:
            width = 58 if kind == "call" else 62
            for i, part in enumerate(textwrap.wrap(text, width) or [""]):
                lines.append((kind, ("  " if i else "") + part))
        for kind, text in lines[-17:]:
            style = {"call": (INK, "bold", 10.5), "note": (INK2, "normal", 10),
                     "result": (BLUE, "normal", 10)}[kind]  # fmt: skip
            fig.text(
                0.03,
                y,
                text,
                family="DejaVu Sans Mono",
                color=style[0],
                weight=style[1],
                fontsize=style[2],
                va="top",
            )
            y -= 0.043

        # right: D_dev curves
        ax = fig.add_axes((0.56, 0.2, 0.41, 0.62))
        ax.set_facecolor(SURFACE)
        for r in self.refs:
            xs, ys = zip(*dev_curve(r), strict=True)
            ax.plot(xs, ys, color=GRAY, linewidth=1.6, zorder=2)
        for r in done:
            xs, ys = zip(*dev_curve(r), strict=True)
            ok = r.result["dev"]["fa"] <= self.limit
            ax.plot(
                xs,
                ys,
                color=PALE if ok else LIGHT,
                linewidth=1.4,
                linestyle="-" if ok else (0, (3, 2)),
                zorder=1,
            )
        if current is not None and upto:
            pts = [(s, v) for s, v in dev_curve(current) if s <= upto]
            if pts:
                xs, ys = zip(*pts, strict=True)
                ax.plot(xs, ys, color=BLUE, linewidth=2.6, zorder=3)
                ax.plot(
                    xs[-1:],
                    ys[-1:],
                    "o",
                    color=BLUE,
                    markersize=7,
                    zorder=4,
                    markeredgecolor=SURFACE,
                    markeredgewidth=2,
                )
                ax.annotate(
                    f"{current.run_id}  {ys[-1]:.1f}",
                    (xs[-1], ys[-1]),
                    xytext=(8, 6),
                    textcoords="offset points",
                    color=INK,
                    fontsize=10,
                )
        ax.set_xlim(0, 1550)
        ax.set_ylim(10, 66)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, labelsize=9, length=0)
        ax.set_xlabel("optimizer step", color=INK2, fontsize=10)
        ax.set_title("D_dev AP during training", color=INK, fontsize=11, loc="left")
        key = [("default recipe (2 seeds)", GRAY, "-"), ("current run", BLUE, "-"),
               ("earlier run, within limit", PALE, "-"),
               ("earlier run, over the limit", LIGHT, (0, (3, 2)))]  # fmt: skip
        for i, (lab, c, ls) in enumerate(key):
            fig.add_artist(
                plt.Line2D(
                    [0.57 + 0.205 * (i % 2), 0.595 + 0.205 * (i % 2)],
                    [0.105 - 0.035 * (i // 2)] * 2,
                    color=c,
                    linestyle=ls,
                    linewidth=2,
                )
            )
            fig.text(
                0.6 + 0.205 * (i % 2),
                0.105 - 0.035 * (i // 2),
                lab,
                fontsize=9,
                color=INK2,
                va="center",
            )

        # budget bar
        fig.text(
            0.03, 0.105, f"budget: {spent} of {BUDGET} steps", fontsize=10, color=INK2, va="center"
        )
        fig.add_artist(plt.Rectangle((0.03, 0.05), 0.47, 0.022, color=GRID))
        fig.add_artist(
            plt.Rectangle((0.03, 0.05), 0.47 * min(1, spent / BUDGET), 0.022, color=BLUE)
        )

        if card:
            fig.add_artist(plt.Rectangle((0.0, 0.0), 1, 1, color=SURFACE, zorder=10))
            y = 0.72
            for i, text in enumerate(card):
                fig.text(
                    0.5,
                    y,
                    text,
                    ha="center",
                    va="center",
                    color=INK if i else BLUE,
                    fontsize=22 if i == 0 else 15,
                    weight="bold" if i == 0 else "normal",
                    zorder=11,
                )
                y -= 0.1 if i == 0 else 0.075
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=DPI, facecolor=SURFACE)
        plt.close(fig)
        self.frames.append((buf.getvalue(), ms))

    def build(self) -> None:
        done: list[runner.Run] = []
        spent = 0
        self.log.append(("call", "get_task()"))
        self.log.append(
            (
                "result",
                "default recipe on D_dev: "
                + ", ".join(f"{r.result['dev']['mean']:.1f}" for r in self.refs)
                + " (two training seeds)",
            )
        )
        self.draw(None, None, done, spent, 2600)
        for r in self.runs:
            spec, res = r.spec, r.result
            self.log.append(
                ("call", f"start_training({short(spec['config'])}, seed={spec['train_seed']})")
            )
            note = spec["note"]
            self.log.append(("note", f'"{note[:150]}{"…" if len(note) > 150 else ""}"'))
            planned = spec["planned_steps"]
            self.draw(r, None, done, spent + planned, 2800)
            curve = dev_curve(r)
            for k in (len(curve) // 3, 2 * len(curve) // 3):
                step, v = curve[k - 1]
                self.log.append(("call", f"watch({r.run_id}) -> step {step}, D_dev {v:.1f}"))
                self.draw(r, step, done, spent + planned, 650)
            spent += r.steps_done()
            dev = res["dev"]
            ok = dev["fa"] <= self.limit
            verdict = "within the limit ✓" if ok else "over the limit ✗"
            self.log.append(
                (
                    "result",
                    f"{r.run_id} done: D_dev {dev['mean']:.1f}, false alarms "
                    f"{dev['fa']:.1f}%, {verdict}",
                )
            )
            self.draw(r, curve[-1][0], done, spent, 1500)
            done.append(r)
        fin = json.loads((runner.TUNE_DIR / "agent" / "final.json").read_text())
        self.log.append(("call", f"submit_final({fin['run_id']}, report)"))
        self.draw(None, None, done, spent, 1800)
        ho = held_out()
        rand = [
            r.result["dev"]["fa"]
            for r in runner.Arm("random").runs()
            if r.result and "dev" in r.result
        ]
        within = sum(fa <= self.limit for fa in rand)
        rnote = (
            f"none of its {len(rand)} runs" if not within else f"{within} of its {len(rand)} runs"
        )
        if ho:
            card = [
                "Held-out test, 3 data seeds (AP50-95 × 100)",
                f"default recipe {ho['default']:.1f}   →   agent's recipe {ho['agent']:.1f}",
                f"random search, same budget: {ho['random']:.1f} ({rnote} within the limit)",
                f"agent's recipe: {short(fin['config'])}",
            ]
            self.draw(None, None, done, spent, 5500, card=card)

    def save(self, path) -> None:
        from PIL import Image

        imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b, _ in self.frames]
        pal = [im.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for im in imgs]
        pal[0].save(
            path,
            save_all=True,
            append_images=pal[1:],
            loop=0,
            optimize=True,
            duration=[ms for _, ms in self.frames],
            disposal=1,
        )


def main() -> None:
    rep = Replay()
    rep.build()
    out = REPORTS_DIR / "tune_replay.gif"
    rep.save(out)
    secs = sum(ms for _, ms in rep.frames) / 1000
    print(f"{out}: {len(rep.frames)} frames, {secs:.0f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
