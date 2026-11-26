"""The README's opening figure: an animated SVG of the agent's loop, CSS only (GitHub shows SVG
animations in <img>, but runs no scripts). The detector before, the agent's four steps appearing
one by one, the loop, the detector after. Numbers: false alarms at equal recall, as in the README:
32% for the start model, 20% for Opus 5.5's first run (a1). That run's check was v1, OWLv2 alone;
step 3 draws the check as it is now, v2.

Usage: uv run python scripts/flow_svg.py   -> reports/figures/agent_flow.svg
"""

from __future__ import annotations

from agentic_synth.config import REPORTS_DIR

OUT = REPORTS_DIR / "figures" / "agent_flow.svg"
T = 14  # seconds per loop
W, H = 1000, 228
STEPS = [("Find mistakes", "D_dev failures"), ("Generate", "images it needs"),
         ("Check", "OWLv2 + VLM"), ("Retrain", "fixed recipe")]  # fmt: skip
SX, SW, SY, SH, GAP = 215, 130, 120, 70, 22


def appear(name: str, at: float) -> str:
    """Keyframes: hidden until `at` seconds, fade in over 0.5 s, stay until the loop ends."""
    a, b = 100 * at / T, 100 * (at + 0.5) / T
    return (f"@keyframes {name}{{0%,{a:.1f}%{{opacity:0}}{b:.1f}%,94%{{opacity:1}}"
            f"100%{{opacity:0}}}}.{name}{{animation:{name} {T}s infinite}}")  # fmt: skip


def main() -> None:
    css, body = [], []
    # the detector before
    css.append(appear("a0", 0.2))
    body.append('<g class="a0"><rect class="bad" x="20" y="105" width="160" height="100" rx="12"/>'
                '<text class="h" x="100" y="138">Start model</text>'
                '<text class="big bad-t" x="100" y="172">32%</text>'
                '<text class="s" x="100" y="193">false alarms</text></g>')  # fmt: skip
    # the agent
    css.append(appear("ag", 1.2))
    xs = [SX + i * (SW + GAP) + SW / 2 for i in range(len(STEPS))]
    moves = "".join(f"{100 * (2.2 + 1.3 * i) / T:.1f}%{{transform:translateX({x - xs[0]:.0f}px)}}"
                    for i, x in enumerate(xs))  # fmt: skip
    loop_back = f"{100 * 7.6 / T:.1f}%{{transform:translateX(0px)}}"
    css.append(f"@keyframes mv{{0%{{transform:translateX(0px)}}{moves}{loop_back}"
               f"{100 * 8.9 / T:.1f}%,100%{{transform:translateX({xs[-1] - xs[0]:.0f}px)}}}}"
               f".mv{{animation:mv {T}s infinite ease-in-out}}")  # fmt: skip
    ax = xs[0]
    body.append(f'<g class="ag"><g class="mv"><g transform="translate({ax:.0f},55)">'
                '<rect class="agent" x="-22" y="-20" width="44" height="34" rx="9"/>'
                '<line class="ln" x1="0" y1="-20" x2="0" y2="-29"/>'
                '<circle class="dot" cx="0" cy="-31" r="3"/>'
                '<circle class="eye" cx="-9" cy="-4" r="4"/>'
                '<circle class="eye" cx="9" cy="-4" r="4"/>'
                '<text class="s" x="0" y="34">agent</text></g></g></g>')  # fmt: skip
    # the steps and the arrows between them
    body.append('<line class="ar a0" x1="180" y1="155" x2="208" y2="155" marker-end="url(#h)"/>')
    for i, (title, sub) in enumerate(STEPS):
        x = SX + i * (SW + GAP)
        name = f"s{i}"
        css.append(appear(name, 2.0 + 1.3 * i))
        arrow = "" if i == 0 else (f'<line class="ar" x1="{x - GAP + 2}" y1="155" x2="{x - 5}" '
                                   'y2="155" marker-end="url(#h)"/>')  # fmt: skip
        body.append(f'<g class="{name}">{arrow}<rect class="step" x="{x}" y="{SY}" width="{SW}" '
                    f'height="{SH}" rx="10"/><text class="h" x="{x + SW / 2}" y="{SY + 30}">'
                    f'{i + 1}. {title}</text><text class="s" x="{x + SW / 2}" y="{SY + 52}">'
                    f'{sub}</text></g>')  # fmt: skip
    # the loop back, from Retrain to Find mistakes
    css.append(appear("lp", 7.3))
    x0, x1 = SX + SW / 2, SX + 3 * (SW + GAP) + SW / 2
    body.append(f'<g class="lp"><path class="ar" d="M{x1} {SY + SH} v28 H{x0} v-22" '
                'marker-end="url(#h)"/>'
                f'<text class="s" x="{(x0 + x1) / 2}" y="{SY + SH + 22}">repeat while the budget '
                'lasts</text></g>')  # fmt: skip
    # the detector after
    rx = SX + 4 * (SW + GAP) - GAP + 30
    css.append(appear("a1", 9.3))
    body.append(f'<g class="a1"><line class="ar" x1="{rx - 28}" y1="155" x2="{rx - 5}" y2="155" '
                f'marker-end="url(#h)"/><rect class="good" x="{rx}" y="105" width="160" '
                f'height="100" rx="12"/><text class="h" x="{rx + 80}" y="138">New detector</text>'
                f'<text class="big good-t" x="{rx + 80}" y="172">20%</text>'
                f'<text class="s" x="{rx + 80}" y="193">false alarms</text></g>')  # fmt: skip
    style = """
:root{--ink:#1f2328;--mut:#59636e;--line:#8c959f;--box:#f6f8fa;--bd:#d1d9e0;--bad:#cf222e;
--badbg:#ffebe9;--good:#1a7f37;--goodbg:#dafbe1;--ag:#0969da;--agbg:#ddf4ff}
@media (prefers-color-scheme:dark){:root{--ink:#e6edf3;--mut:#9198a1;--line:#6e7681;
--box:#151b23;--bd:#3d444d;--bad:#ff7b72;--badbg:#3c1618;--good:#3fb950;--goodbg:#12261e;
--ag:#4493f8;--agbg:#121d2f}}
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
text-anchor:middle;fill:var(--ink)}
.h{font-size:15px;font-weight:600}.s{font-size:12px;fill:var(--mut)}
.big{font-size:30px;font-weight:700}.bad-t{fill:var(--bad)}.good-t{fill:var(--good)}
.step{fill:var(--box);stroke:var(--bd);stroke-width:1.5}
.bad{fill:var(--badbg);stroke:var(--bad);stroke-width:2}
.good{fill:var(--goodbg);stroke:var(--good);stroke-width:2}
.agent{fill:var(--agbg);stroke:var(--ag);stroke-width:2}.eye,.dot{fill:var(--ag)}
.ln{stroke:var(--ag);stroke-width:2}
.ar{stroke:var(--line);stroke-width:2;fill:none}#h path{fill:var(--line)}
"""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
           f'height="{H}" role="img" aria-label="The agent finds the start model\'s mistakes, '
           'generates images, checks them and retrains, in a loop: false alarms fall from 32% '
           'to 20%."><defs><marker id="h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
           'markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z"/></marker></defs>'
           f'<style>{style}{"".join(css)}</style>{"".join(body)}</svg>\n')  # fmt: skip
    OUT.write_text(svg)
    print(OUT, len(svg), "bytes")


if __name__ == "__main__":
    main()
