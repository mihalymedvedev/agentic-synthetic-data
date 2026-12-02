"""The README's "How it works" figures, one run in each mode as an animated SVG, CSS only (GitHub
shows SVG animations in <img>, but runs no scripts). The purple chips are the neural networks each
step runs. With reduced motion the figures stand still.
- agent mode: the agent calls the MCP server's tools one step after another; the loop repeats
  while the budget lasts; the submitted model is scored outside the agent;
- workflow mode: fixed code (improve/workflow.py) calls the same tools in the same order every
  round, and Qwen3.5-9B only writes each round's image sets.

Usage: uv run python scripts/how_svg.py
       -> reports/figures/how_it_works.svg (agent mode), reports/figures/how_workflow.svg
"""

from __future__ import annotations

from agentic_synth.config import REPORTS_DIR

FIGURES = REPORTS_DIR / "figures"
T = 16.0  # seconds per loop

STYLE = """
:root{--ink:#1f2328;--mut:#59636e;--line:#8c959f;--box:#f6f8fa;--bd:#d1d9e0;--ag:#0969da;
--agbg:#ddf4ff;--bg:#ffffff;--nn:#8250df;--nnbg:#fbefff;--nnt:#6639ba}
@media (prefers-color-scheme:dark){:root{--ink:#e6edf3;--mut:#9198a1;--line:#6e7681;
--box:#151b23;--bd:#3d444d;--ag:#4493f8;--agbg:#121d2f;--bg:#0d1117;--nn:#ab7df8;
--nnbg:#231a33;--nnt:#d2b9fd}}
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
text-anchor:middle;fill:var(--ink)}
.l{text-anchor:start}.e{text-anchor:end}.h{font-size:14.5px;font-weight:600}
.hb{font-size:13px;font-weight:600}.h2{font-size:13.5px;font-weight:600}
.s{font-size:12px;fill:var(--mut)}.sn{font-size:11px;fill:var(--mut)}.b{font-size:12.5px}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11.5px;
fill:var(--mut)}.ms{font-size:10.5px}
.bg{fill:var(--bg)}.agentbox{fill:var(--agbg);stroke:var(--ag);stroke-width:2}
.srv{fill:none;stroke:var(--bd);stroke-width:1.5;stroke-dasharray:6 5}
.row,.after{fill:var(--box);stroke:var(--bd);stroke-width:1.5}
.plan{fill:var(--agbg);stroke:var(--ag);stroke-width:2}
.code{fill:var(--box);stroke:var(--line);stroke-width:1.5}
.icon{fill:var(--bg);stroke:var(--ink);stroke-width:1.5}
.nn{fill:var(--nnbg);stroke:var(--nn);stroke-width:1.5}
.nnn{font-size:12.5px;font-weight:600;fill:var(--nnt)}.nnk{font-size:10px;fill:var(--mut)}
.robot{fill:var(--bg);stroke:var(--ag);stroke-width:2}.eye,.dot,.pk{fill:var(--ag)}
.ln{stroke:var(--ag);stroke-width:2}
.ar{stroke:var(--line);stroke-width:2;fill:none}#h path{fill:var(--line)}
.hl,.hlp{fill:none;stroke:var(--ag);stroke-width:3;opacity:0}.dt{opacity:0}
@media (prefers-reduced-motion:reduce){.hl,.hlp,.dt{animation:none}}
"""


def keyframes(name: str, stops: list[tuple[float, str]]) -> str:
    """CSS keyframes from (seconds, declarations) pairs, plus the class that runs them."""
    body = "".join(f"{100 * t / T:.2f}%{{{css}}}" for t, css in stops)
    return f"@keyframes {name}{{{body}}}.{name}{{animation:{name} {T:g}s infinite}}"


def glow(name: str, a: float, b: float) -> str:
    """Opacity 0, fading in after `a` seconds, out before `b`."""
    stops = [(0, 0), (a + 0.35, 0), (a + 0.6, 1), (b - 0.6, 1), (b - 0.35, 0), (T, 0)]
    return keyframes(name, [(t, f"opacity:{op}") for t, op in stops])


def trip(name: str, a: float, b: float, dx: float, dy: float = 0) -> str:
    """A tool call: a dot goes from the caller to the step after `a`, and back before `b`."""
    stops = [(0, 0, 0), (a, 0, 0), (a + 0.05, 1, 0), (a + 0.5, 1, 1), (a + 0.6, 0, 1),
             (b - 0.7, 0, 1), (b - 0.65, 1, 1), (b - 0.15, 1, 0), (b - 0.05, 0, 0),
             (T, 0, 0)]  # fmt: skip
    css = [
        (t, f"opacity:{op};transform:translate({f * dx:g}px,{f * dy:g}px)") for t, op, f in stops
    ]
    return keyframes(name, css)


def path_dot(name: str, a: float, moves: list[tuple[float, float, float]]) -> str:
    """A dot along a path: shown at `a`, moved by (seconds, dx, dy) waypoints, then hidden."""

    def at(op: int, x: float, y: float) -> str:
        return f"opacity:{op};transform:translate({x:g}px,{y:g}px)"

    stops = [(0, at(0, 0, 0)), (a, at(0, 0, 0)), (a + 0.05, at(1, 0, 0))]
    stops += [(t, at(1, x, y)) for t, x, y in moves]
    t, x, y = moves[-1]
    return keyframes(name, [*stops, (t + 0.1, at(0, x, y)), (T, at(0, x, y))])


def text(x: float, y: float, s: str, cls: str) -> str:
    return f'<text class="{cls}" x="{x:g}" y="{y:g}">{s}</text>'


def rect(x: float, y: float, w: float, h: float, cls: str, r: int = 10) -> str:
    return f'<rect class="{cls}" x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}"/>'


def arrow(x1: float, y1: float, x2: float, y2: float) -> str:
    return (
        f'<line class="ar" x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" marker-end="url(#h)"/>'
    )


def dot(name: str, x: float, y: float) -> str:
    return f'<g class="dt {name}"><circle class="pk" cx="{x:g}" cy="{y:g}" r="4.5"/></g>'


def chip(x: float, y: float, w: float, h: float, name: str, kind: str) -> str:
    """A neural network: its name and what it is."""
    return (
        rect(x, y, w, h, "nn", 8)
        + text(x + w / 2, y + h / 2 - 2, name, "nnn")
        + text(x + w / 2, y + h / 2 + 12, kind, "nnk")
    )


def svg(w: int, h: int, label: str, css: list[str], body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
        f'height="{h}" role="img" aria-label="{label}"><defs><marker id="h" '
        'viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto"><path d="M0 0L10 5L0 10z"/></marker></defs>'
        f"<style>{STYLE}{''.join(css)}</style>{''.join(body)}</svg>\n"
    )


# --- agent mode ------------------------------------------------------------------------------
AGENT = (16, 16, 212, 416)  # x, y, width, height
SERVER = (250, 16, 734, 416)
RX, RW, RH, RY0, RSTEP = 292, 640, 62, 56, 74  # the steps' rows
CHIP_X, CHIP_W, CHIP_GAP, DESC_X = 490, 116, 8, 746
AFTER = (292, 452, 640, 88)
# title, tools, (model, what it is), two description lines, when the step is active (seconds)
STEPS = [
    ("1. Find mistakes", "evaluate · show_failures", [("YOLO26n", "detector")],
     ("scores D_dev; image sheets", "of the photos it gets wrong"), (0.3, 2.6)),
    ("2. Generate", "generate_images",
     [("Z-Image-Turbo", "text-to-image"), ("FLUX 3 Klein", "text-to-image + box")],
     ("one image per caption;", "look-alikes get no box"), (2.6, 4.9)),
    ("3. Check", "show_images",
     [("OWLv2", "zero-shot detector"), ("Qwen3.5-9B", "vision-language (v2)")],
     ("kept only if OWLv2 finds", "its animal; boxes → labels"), (4.9, 7.2)),
    ("4. Retrain", "train", [("YOLO26n", "fine-tuned")],
     ("from a COCO base that knows", "bears: 1000 steps, ~17 min"), (7.2, 9.5)),
    ("5. Submit", "submit_final", [],
     ("one model, and the agent's", "own report"), (10.9, 13.0)),
]  # fmt: skip
LOOP = (9.5, 10.9)
SCORED = (13.0, 15.6)


def agent_figure() -> str:
    css: list[str] = []
    ax, ay, aw, ah = AGENT
    sx, sy, sw, sh = SERVER
    body = [
        rect(0, 0, 1000, 560, "bg", 14),
        rect(ax, ay, aw, ah, "agentbox", 12),
        rect(sx, sy, sw, sh, "srv", 12),
    ]
    # the agent: the same robot as in the README's opening figure, then what it decides and sees
    cx = ax + aw / 2
    body.append(
        f'<g transform="translate({cx:g},66)">'
        '<rect class="robot" x="-22" y="-20" width="44" height="34" rx="9"/>'
        '<line class="ln" x1="0" y1="-20" x2="0" y2="-29"/>'
        '<circle class="dot" cx="0" cy="-31" r="3"/>'
        '<circle class="eye" cx="-9" cy="-4" r="4"/>'
        '<circle class="eye" cx="9" cy="-4" r="4"/></g>'
    )
    lines = [(124, "The agent", "h"), (146, "Opus 5.5 in Claude Code,", "s"),
             (162, "or Qwen3.5-9B in this", "s"), (178, "repo's own loop", "s"),
             (222, "It decides what to", "b"), (239, "generate, which image", "b"),
             (256, "sets each training uses,", "b"), (273, "and when to stop.", "b"),
             (318, "It sees D_dev's numbers", "b"), (335, "and image sheets,", "b"),
             (352, "never D_test.", "b")]  # fmt: skip
    body += [text(cx, y, s, c) for y, s, c in lines]
    body.append(
        f'<text class="l" x="{sx + 18}" y="{sy + 24}"><tspan class="hb">MCP server '
        'asd-improve</tspan><tspan class="s" dx="10">the tools, the budget, and a log of '
        "every call</tspan></text>"
    )
    # the steps: a row each, with the tool call from the agent and the models it runs
    mids = []
    for i, (title, tools, models, desc, (a, b)) in enumerate(STEPS):
        y = RY0 + i * RSTEP
        mid = y + RH / 2
        mids.append(mid)
        body.append(arrow(ax + aw + 2, mid, RX - 5, mid))
        body.append(rect(RX, y, RW, RH, "row"))
        body += [text(RX + 16, y + 27, title, "h l"), text(RX + 16, y + 46, tools, "mono l")]
        for j, (name, kind) in enumerate(models):
            body.append(chip(CHIP_X + j * (CHIP_W + CHIP_GAP), y + 11, CHIP_W, 40, name, kind))
        body += [text(DESC_X, y + 27, desc[0], "s l"), text(DESC_X, y + 44, desc[1], "s l")]
        body.append(rect(RX, y, RW, RH, f"hl r{i}"))
        css.append(glow(f"r{i}", a, b))
        x0 = ax + aw + 8
        body.append(dot(f"d{i}", x0, mid))
        css.append(trip(f"d{i}", a, b, RX - 10 - x0))
    # the loop back, from Retrain to Find mistakes
    right, top, bottom = RX + RW, mids[0], mids[3]
    loop = f"M{right} {bottom:g} H{right + 26} V{top:g} H{right + 5}"
    body.append(f'<path class="ar" d="{loop}" marker-end="url(#h)"/>')
    body.append(f'<path class="hlp lp" d="{loop}"/>')
    css.append(glow("lp", *LOOP))
    lx, ly = right + 45, (top + bottom) / 2
    body.append(
        f'<text class="s" transform="rotate(-90 {lx:g} {ly:g})" x="{lx:g}" y="{ly:g}">'
        "repeat while the budget lasts</text>"
    )
    body.append(dot("dl", right, bottom))
    a = LOOP[0]
    css.append(path_dot("dl", a, [(a + 0.3, 26, 0), (a + 0.9, 26, top - bottom),
                                  (a + 1.1, 5, top - bottom)]))  # fmt: skip
    # after the run: outside the agent
    fx, fy, fw, fh = AFTER
    sub_y = RY0 + 4 * RSTEP + RH
    body.append(arrow(RX + RW / 2, sub_y, RX + RW / 2, fy - 5))
    body.append(dot("da", RX + RW / 2, sub_y + 4))
    a = STEPS[4][4][1] - 0.5
    css.append(path_dot("da", a, [(a + 0.4, 0, fy - sub_y - 12)]))
    body.append(rect(fx, fy, fw, fh, "after", 12))
    body += [
        text(fx + 16, fy + 27, "After the run, outside the agent", "h l"),
        text(
            fx + 16,
            fy + 50,
            "the submitted model's image sets are trained again on three data seeds, and scored",
            "s l",
        ),
        text(fx + 16, fy + 68, "on D_test, which no agent sees", "s l"),
    ]
    body.append(rect(fx, fy, fw, fh, "hl ra", 12))
    css.append(glow("ra", *SCORED))
    # the legend
    body.append(rect(ax + 8, fy + 10, 46, 22, "nn", 6))
    body += [
        text(ax + 62, fy + 26, "a neural network", "s l"),
        text(ax + 8, fy + 56, "Every tool call is logged:", "s l"),
        text(ax + 8, fy + 74, "evidence/runs/…/calls.jsonl", "mono l"),
    ]
    label = (
        "How one run works in agent mode: the agent calls the MCP server's tools in turn. "
        "1, find the mistakes: YOLO26n scores D_dev. 2, generate images with Z-Image-Turbo or "
        "FLUX 3 Klein. 3, check them with OWLv2 and Qwen3.5-9B. 4, retrain YOLO26n. Repeat "
        "while the budget lasts. 5, submit one model; outside the agent, its image sets are "
        "trained again and scored on D_test, which no agent sees."
    )
    return svg(1000, 560, label, css, body)


# --- workflow mode ---------------------------------------------------------------------------
WF_H = 404
CODE = (16, 16, 968, 64)
BX0, BW, BGAP, BY, BH = 22, 146, 16, 112, 146  # the steps' boxes, left to right
# title, tool lines (or a note in grey), (model, what it is), lines under the models, active
WF_STEPS = [
    ("1. Find mistakes", ["evaluate", "show_failures"], [("YOLO26n", "detector")],
     ["D_dev numbers and", "sheets of its mistakes"], (0.3, 1.9)),
    ("2. Plan", [], [("Qwen3.5-9B", "writes the image sets")],
     ["at most 30 images;", "a refused plan goes back"], (1.9, 4.3)),
    ("3. Generate", ["generate_images"],
     [("Z-Image-Turbo", "text-to-image"), ("FLUX 3 Klein", "text-to-image + box")], [],
     (4.3, 5.9)),
    ("4. Check", [], [("OWLv2", "zero-shot detector"), ("Qwen3.5-9B", "vision-language (v2)")],
     [], (5.9, 7.5)),
    ("5. Retrain", ["train"], [("YOLO26n", "fine-tuned")], ["new D_dev and", "D_val numbers"],
     (7.5, 9.1)),
    ("6. Stop?", [], [],
     ["stop if D_val gained", "&lt; 1.5 AP and &lt; 3 points", "fewer false alarms,",
      "or after round 5"], (9.1, 10.5)),
]  # fmt: skip
NOTES = {1: "the model's only job", 3: "every image", 5: "the server's stop rule"}
WF_LOOP, WF_STOP, WF_AFTER = (10.5, 11.9), (11.9, 13.5), (13.5, 15.6)


def workflow_figure() -> str:
    css: list[str] = []
    cx0, cy0, cw, ch = CODE
    body = [
        rect(0, 0, 1000, WF_H, "bg", 14),
        rect(cx0, cy0, cw, ch, "code", 12),
        rect(cx0 + 16, cy0 + 14, 36, 36, "icon", 8),
        text(cx0 + 34, cy0 + 37, "{ }", "mono hb"),
        text(
            cx0 + 66,
            cy0 + 26,
            "Workflow mode: fixed code runs every round in the same order",
            "h l",
        ),
        text(
            cx0 + 66,
            cy0 + 46,
            "improve/workflow.py · the same MCP server, tools, budget, "
            "image check and stop rule as the agents' runs in rounds · at most 5 rounds",
            "s l",
        ),
    ]
    xs = [BX0 + i * (BW + BGAP) for i in range(len(WF_STEPS))]
    mid_y = BY + BH / 2
    for i, (title, tools, models, notes, (a, b)) in enumerate(WF_STEPS):
        x, cx = xs[i], xs[i] + BW / 2
        body.append(arrow(cx, cy0 + ch + 2, cx, BY - 5))
        if i:
            body.append(arrow(xs[i - 1] + BW + 2, mid_y, x - 4, mid_y))
        body.append(rect(x, BY, BW, BH, "plan" if i == 1 else "row"))
        body.append(text(cx, BY + 24, title, "h2"))
        if tools:
            body += [text(cx, BY + 42 + 14 * k, t, "mono ms") for k, t in enumerate(tools)]
        else:
            body.append(text(cx, BY + 42, NOTES[i], "sn"))
        for j, (name, kind) in enumerate(models):
            body.append(chip(x + 9, BY + 64 + 40 * j, BW - 18, 34, name, kind))
        y0 = BY + (64 if not models else 118 if len(models) == 1 else 150)
        body += [text(cx, y0 + 15 * k, line, "sn") for k, line in enumerate(notes)]
        body.append(rect(x, BY, BW, BH, f"hl w{i}"))
        css.append(glow(f"w{i}", a, b))
        body.append(dot(f"c{i}", cx, cy0 + ch + 6))
        css.append(trip(f"c{i}", a, b, 0, BY - cy0 - ch - 14))
    # no: the next round; yes: submit
    bottom = BY + BH
    x6 = xs[-1]
    loop = f"M{x6 + 30} {bottom} V{bottom + 20} H{xs[0] + BW / 2:g} V{bottom + 5}"
    body.append(f'<path class="ar" d="{loop}" marker-end="url(#h)"/>')
    body.append(f'<path class="hlp wl" d="{loop}"/>')
    css.append(glow("wl", *WF_LOOP))
    body.append(
        text(
            (xs[0] + x6) / 2 + BW / 2,
            bottom + 38,
            "no: the next round, with every image set kept so far",
            "s",
        )
    )
    body.append(dot("cl", x6 + 30, bottom))
    a = WF_LOOP[0]
    span = x6 + 30 - xs[0] - BW / 2
    css.append(path_dot("cl", a, [(a + 0.25, 0, 20), (a + 0.95, -span, 20),
                                  (a + 1.1, -span, 5)]))  # fmt: skip
    sx = x6 + BW - 30
    sub = (700, 316, 1000 - 22 - 700, 72)
    body.append(arrow(sx, bottom, sx, sub[1] - 5))
    body.append(text(sx - 8, bottom + 38, "yes", "s e"))
    body.append(dot("cs", sx, bottom + 4))
    a = WF_STOP[0]
    css.append(path_dot("cs", a, [(a + 0.45, 0, sub[1] - bottom - 14)]))
    body.append(rect(*sub, "row", 12))
    body += [
        text(sub[0] + 16, sub[1] + 24, "Submit, by a fixed rule", "h2 l"),
        text(sub[0] + 16, sub[1] + 44, "fewest D_val false alarms among the", "sn l"),
        text(sub[0] + 16, sub[1] + 60, "rounds with AP at most 1 below start", "sn l"),
    ]
    body.append(rect(*sub, "hl ws", 12))
    css.append(glow("ws", *WF_STOP))
    aft = (22, 316, 660, 72)
    body.append(arrow(sub[0] - 2, sub[1] + 36, aft[0] + aft[2] + 5, sub[1] + 36))
    body.append(rect(*aft, "after", 12))
    body += [
        text(aft[0] + 16, aft[1] + 24, "After the run", "h2 l"),
        text(
            aft[0] + 16,
            aft[1] + 44,
            "the submitted round's image sets are trained again on "
            "data seeds 0, 1 and 2, and scored on D_test,",
            "sn l",
        ),
        text(aft[0] + 16, aft[1] + 60, "which the run never sees", "sn l"),
    ]
    body.append(rect(*aft, "hl wa", 12))
    css.append(glow("wa", *WF_AFTER))
    label = (
        "How one run works in workflow mode: fixed code calls the same tools in the same "
        "order every round. 1, find the mistakes: YOLO26n scores D_dev. 2, Qwen3.5-9B writes "
        "the round's image sets, its only decision. 3, generate them with Z-Image-Turbo or "
        "FLUX 3 Klein. 4, every image is checked with OWLv2 and Qwen3.5-9B. 5, retrain "
        "YOLO26n and score D_dev and D_val. 6, stop by the server's rule or after round 5, "
        "else the next round. A fixed rule submits one round's model; after the run its image "
        "sets are trained again and scored on D_test."
    )
    return svg(1000, WF_H, label, css, body)


def main() -> None:
    for name, draw in (("how_it_works.svg", agent_figure), ("how_workflow.svg", workflow_figure)):
        out = FIGURES / name
        out.write_text(draw())
        print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
