"""The README's opening figure: the agent's loop as one SVG, CSS only (GitHub shows SVG in <img>,
but runs no scripts). The detector before, the agent's four steps, the loop, the detector after.

The figure is whole in its first frame, and in a viewer that plays no animation (a file
preview, a thumbnail): every box, arrow and number is drawn as it is, with no fade-in. The one
thing that moves is the agent's icon, which glides from step to step; where animations are off,
or the reader asked for reduced motion, it stays over step 1.

Numbers: false alarms at equal recall, as in the README. 32% is the start model, measured. The
figure of about 20% is illustrative, not one run's result, and the box says so: the best runs
reach about that, and the README's Result table has every number. Step 3 draws the image check
as it is now, v2; the first eight runs' check was v1, OWLv2 alone.

Usage: uv run python scripts/flow_svg.py   -> reports/figures/agent_flow.svg
"""

from __future__ import annotations

from agentic_synth.config import REPORTS_DIR

OUT = REPORTS_DIR / "figures" / "agent_flow.svg"
T = 12  # seconds for the agent's icon to go over the four steps and back
W, H = 1000, 232
STEPS = [("Find mistakes", "D_dev failures"), ("Generate", "images it needs"),
         ("Check", "OWLv2 + VLM"), ("Retrain", "fixed recipe")]  # fmt: skip
SX, SW, SY, SH, GAP = 215, 130, 120, 70, 22
BY, BH = 100, 116  # the two detector boxes: top and height
ALT = (
    "The agent finds the start model's mistakes, generates images, checks them and retrains, "
    "in a loop. False alarms: 32% for the start model, measured; about 20% after the loop, an "
    "illustrative figure, not one run's result."
)


def detector(x: float, kind: str, title: str, number: str, note: str) -> str:
    """A detector's box: its name, its false alarms, and what kind of number that is."""
    cx = x + 80
    return (
        f'<rect class="{kind}" x="{x}" y="{BY}" width="160" height="{BH}" rx="12"/>'
        f'<text class="h" x="{cx}" y="{BY + 30}">{title}</text>'
        f'<text class="big {kind}-t" x="{cx}" y="{BY + 64}">{number}</text>'
        f'<text class="s" x="{cx}" y="{BY + 84}">false alarms</text>'
        f'<text class="s note" x="{cx}" y="{BY + 101}">{note}</text>'
    )


def main() -> None:
    body = []
    # the detector before, and the arrow into the loop
    body.append(detector(20, "bad", "Start model", "32%", "measured"))
    body.append('<line class="ar" x1="180" y1="155" x2="208" y2="155" marker-end="url(#h)"/>')
    # the agent: the one thing that moves, from step to step and back to the first
    xs = [SX + i * (SW + GAP) + SW / 2 for i in range(len(STEPS))]
    stops = [(0, 0), (12, 0)]  # (percent of T, step): it waits over a step, then glides on
    for i in range(1, len(xs)):
        stops += [(20 * i + 2, i), (20 * i + 12, i)]
    stops += [(82, 0), (100, 0)]
    moves = "".join(f"{t}%{{transform:translateX({xs[i] - xs[0]:.0f}px)}}" for t, i in stops)
    css = (
        f"@keyframes mv{{{moves}}}.mv{{animation:mv {T}s infinite ease-in-out}}"
        "@media (prefers-reduced-motion:reduce){.mv{animation:none}}"
    )
    body.append(
        f'<g class="mv"><g transform="translate({xs[0]:.0f},55)">'
        '<rect class="agent" x="-22" y="-20" width="44" height="34" rx="9"/>'
        '<line class="ln" x1="0" y1="-20" x2="0" y2="-29"/>'
        '<circle class="dot" cx="0" cy="-31" r="3"/>'
        '<circle class="eye" cx="-9" cy="-4" r="4"/>'
        '<circle class="eye" cx="9" cy="-4" r="4"/>'
        '<text class="s" x="0" y="34">agent</text></g></g>'
    )
    # the steps and the arrows between them
    for i, (title, sub) in enumerate(STEPS):
        x = SX + i * (SW + GAP)
        if i:
            body.append(
                f'<line class="ar" x1="{x - GAP + 2}" y1="155" x2="{x - 5}" y2="155" '
                'marker-end="url(#h)"/>'
            )
        body.append(
            f'<rect class="step" x="{x}" y="{SY}" width="{SW}" height="{SH}" rx="10"/>'
            f'<text class="h" x="{x + SW / 2}" y="{SY + 30}">{i + 1}. {title}</text>'
            f'<text class="s" x="{x + SW / 2}" y="{SY + 52}">{sub}</text>'
        )
    # the loop back, from Retrain to Find mistakes
    x0, x1 = SX + SW / 2, SX + 3 * (SW + GAP) + SW / 2
    body.append(
        f'<path class="ar" d="M{x1} {SY + SH} v28 H{x0} v-22" marker-end="url(#h)"/>'
        f'<text class="s" x="{(x0 + x1) / 2}" y="{SY + SH + 22}">repeat while the budget '
        "lasts</text>"
    )
    # the detector after
    rx = SX + 4 * (SW + GAP) - GAP + 30
    body.append(
        f'<line class="ar" x1="{rx - 28}" y1="155" x2="{rx - 5}" y2="155" marker-end="url(#h)"/>'
    )
    body.append(detector(rx, "good", "New detector", "about 20%", "illustrative, not one run"))
    style = """
:root{--ink:#1f2328;--mut:#59636e;--line:#8c959f;--box:#f6f8fa;--bd:#d1d9e0;--bad:#cf222e;
--badbg:#ffebe9;--good:#1a7f37;--goodbg:#dafbe1;--ag:#0969da;--agbg:#ddf4ff}
@media (prefers-color-scheme:dark){:root{--ink:#e6edf3;--mut:#9198a1;--line:#6e7681;
--box:#151b23;--bd:#3d444d;--bad:#ff7b72;--badbg:#3c1618;--good:#3fb950;--goodbg:#12261e;
--ag:#4493f8;--agbg:#121d2f}}
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
text-anchor:middle;fill:var(--ink)}
.h{font-size:15px;font-weight:600}.s{font-size:12px;fill:var(--mut)}
.big{font-size:26px;font-weight:700}.bad-t{fill:var(--bad)}.good-t{fill:var(--good)}
.note{font-style:italic}
.step{fill:var(--box);stroke:var(--bd);stroke-width:1.5}
.bad{fill:var(--badbg);stroke:var(--bad);stroke-width:2}
.good{fill:var(--goodbg);stroke:var(--good);stroke-width:2}
.agent{fill:var(--agbg);stroke:var(--ag);stroke-width:2}.eye,.dot{fill:var(--ag)}
.ln{stroke:var(--ag);stroke-width:2}
.ar{stroke:var(--line);stroke-width:2;fill:none}#h path{fill:var(--line)}
"""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
        f'height="{H}" role="img" aria-label="{ALT}"><defs><marker id="h" '
        'viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0 0L10 5L0 10z"/></marker></defs><style>{style}{css}</style>'
        f"{''.join(body)}</svg>\n"
    )
    OUT.write_text(svg)
    print(OUT, len(svg), "bytes")


if __name__ == "__main__":
    main()
