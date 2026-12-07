"""Uncertainty next to Experiment B's verdicts. Writes reports/uncertainty.md from stored results
only. No model is read and nothing is drawn at random, so `make verify` rebuilds the report
from evidence/.

The success rule (improve/analysis.py: success) and every verdict are the other reports', and
stay as they are. For each scored run this adds, on D_test against the control:

  over the data seeds   a 95% interval for the false-alarm difference and for the AP difference,
                        from the three per-seed differences (Student's t, 2 degrees of freedom)
  from the photo counts a 95% interval for the false-alarm difference from the numbers of D_test
                        photos with a detection, the run's and the control's taken as
                        independent, which they are not: a bound, not a paired interval
  with a margin         whether the rule's false-alarm clause still holds when "fewer" has to be
                        fewer by the training-seed noise of the false alarms at 0.25, the mean
                        absolute difference between two training seeds on the same data
                        (reports/matched_recall.md; scripts/matched_recall.py: seed_diffs)
  the AP limit          how far the mean AP difference is from the rule's limit of -1

and the same per group of runs, with a 95% interval over the group's runs. Last, a check of how
much the verdicts hang on the control's draw: the rule read against the mean of the control's
models at training seeds 0, 1 and 2 on each data seed, in place of one model, and the rule with
a minimum effect fixed for the runs from b11 and o1 on (improve/analysis.py: MIN_EFFECT).

Not possible from the stored results: a paired bootstrap over D_test's photos. evidence/ has,
per model, the number of photos with a detection, not which photos (evidence/README.md:
predictions are not copied).

Usage: uv run python scripts/uncertainty_report.py
"""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import improve_run as ir  # noqa: E402
import matched_recall as mr  # noqa: E402
import rounds_run as rr  # noqa: E402

from agentic_synth.config import REPORTS_DIR, AgentRun, run_registry  # noqa: E402
from agentic_synth.improve import analysis  # noqa: E402

ROOT = rr.ROOT  # runs/rounds
REG = run_registry()
CONTROL, BY_HAND = "real50_pos", "real50_neg"  # Experiment B's hand-made arms (bears_run.py)
CONTROL_SEEDS = (0, 1, 2)  # the control's training seeds on every data seed (seed_queue.sh)
AP_LIMIT = -1.0  # the success rule's AP clause: a mean AP at most 1 point below the control's
Z975 = 1.960  # the normal distribution's 97.5% point
# Student's t, 97.5% point, by degrees of freedom: a 95% interval from n values has n - 1.
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
GROUPS = (  # the README's groups of runs, in its order
    "Opus 5.5 as the agent",
    "Qwen3.5-9B as the agent, image check v1",
    "Qwen3.5-9B as the agent, image check v2",
    "workflow mode, kinds named, stop rule v1",
    "workflow mode, kinds named, stop rule v2",
    "workflow mode, blind, stop rule v1",
    "workflow mode, blind, stop rule v2",
    "workflow mode, blind by the server, check v3, stop rule v2",
    "open loop, Qwen3.5-9B planning once",
)


def group_of(r: AgentRun) -> str:
    if r.mode == "open":
        return GROUPS[-1]
    if r.mode == "workflow" and r.blind and r.check >= 3:
        return f"workflow mode, blind by the server, check v3, stop rule v{r.stop}"
    if r.mode == "workflow":
        return f"workflow mode, {'blind' if r.blind else 'kinds named'}, stop rule v{r.stop}"
    if r.model == "opus":
        return GROUPS[0]
    return f"Qwen3.5-9B as the agent, image check v{r.check}"


def name_of(r: AgentRun) -> str:
    """The run's name as the README has it: the arm, and "free q1" or "rounds q1" for an arm
    that is a run in both folders."""
    twice = sum(x.arm == r.arm for x in REG.every) > 1
    return f"{'free' if r.mode == 'free' else 'rounds'} {r.arm}" if twice else r.arm


def t_interval(v: list[float]) -> tuple[float, float]:
    """A 95% interval for the mean of a few values taken as independent draws: the mean +/-
    Student's t x the standard deviation / sqrt(n)."""
    if len(v) - 1 not in T975:
        raise ValueError(f"no t value for {len(v)} values")
    half = T975[len(v) - 1] * st.stdev(v) / math.sqrt(len(v))
    return st.mean(v) - half, st.mean(v) + half


def count_se(run: list[int], ctrl: list[int]) -> float:
    """The standard error, in points, of a false-alarm difference on one data seed, from the
    counts alone. run, ctrl: [photos with a detection, photos]. The two rates are taken as
    independent binomial samples, so the photos they share are not used."""
    (k, n), (kc, nc) = run, ctrl
    p, pc = k / n, kc / nc
    return 100 * math.sqrt(p * (1 - p) / n + pc * (1 - pc) / nc)


def count_interval(d_fa: list[float], run: list[list[int]], ctrl: list[list[int]]) -> tuple:
    """A 95% interval for the mean false-alarm difference from the photo counts: the mean +/-
    1.96 x the mean of the per-seed standard errors (count_se). The mean of the standard errors
    is the mean's standard error if the three data seeds' errors move together, which is the
    largest it can be: the three models are scored on the same photos."""
    se = st.mean(count_se(r, c) for r, c in zip(run, ctrl, strict=True))
    return st.mean(d_fa) - Z975 * se, st.mean(d_fa) + Z975 * se


def fa_clause(d_fa: list[float], margin: float = 0.0) -> bool:
    """The success rule's false-alarm clause, with a margin: fewer false alarms than the control
    by more than `margin` points, on average and on at least 2 of the 3 data seeds. With no
    margin it is the clause of analysis.success."""
    return st.mean(d_fa) < -margin and sum(x < -margin for x in d_fa) >= 2


def seed_noise(metric: str) -> dict:
    """How much a training seed alone moves a metric (matched_recall.py: seed_diffs), as
    reports/matched_recall.md prints it: the mean absolute difference to one decimal."""
    diffs = mr.seed_diffs(metric, mr.load_curves())
    return {"mean": round(st.mean(diffs), 1), "max": max(diffs), "pairs": len(diffs)}


def control_counts(arm: str, ts0: int = ir.SEED0_TS) -> dict[int, list[int]]:
    """A hand-made arm's D_test photos without a bear or panda, per data seed: [those with a
    detection, all], the counts behind improve_run.experiment_b's false-alarm rate. Data seed 0
    at training seed ts0, the others at 0, as improve_run.hand_made."""
    out = {}
    for ds in ir.SEEDS:
        stem = f"bears_{arm}_s{ds}" + (f"_t{ts0}" if ds == 0 and ts0 else "")
        c = json.loads((ir.RUNS_DIR / "bears" / f"{stem}.json").read_text())
        out[ds] = [
            c["test_confusion"]["neg_images_with_detection"],
            c["test_confusion"]["neg_images"],
        ]
    return out


def against(
    name: str, group: str, by: dict[int, dict], ctrl: dict, counts: dict, verdict: bool = True
) -> dict:
    """A model's D_test results on the three data seeds against the control's: the differences
    the success rule reads, the rule's verdict, and the intervals. by: per data seed, "mean"
    (AP), "fa" (false alarms, percent) and "fa_n" ([photos with a detection, photos]).
    verdict=False: a model the reports give no verdict for; its row has none either."""
    d_fa = [by[ds]["fa"] - ctrl[ds]["fa"] for ds in ir.SEEDS]
    d_ap = [by[ds]["mean"] - ctrl[ds]["mean"] for ds in ir.SEEDS]
    ok = analysis.success(d_fa, st.mean(d_ap))
    if ok != (fa_clause(d_fa) and st.mean(d_ap) >= AP_LIMIT):
        raise RuntimeError(f"{name}: the two clauses do not give analysis.success")
    return {
        "name": name,
        "group": group,
        "by": by,
        "d_fa": d_fa,
        "d_ap": d_ap,
        "lower": sum(x < 0 for x in d_fa),
        "ok": ok,
        "verdict": verdict,
        "fa_seeds": t_interval(d_fa),
        "fa_counts": count_interval(
            d_fa, [by[ds]["fa_n"] for ds in ir.SEEDS], [counts[ds] for ds in ir.SEEDS]
        ),
        "ap_seeds": t_interval(d_ap),
    }


def rows() -> tuple[list[dict], list[dict], dict]:
    """The scored runs, in the groups' order; the other models the reports compare with the
    control (the look-alikes chosen by hand, which have no verdict, and a1's and a2's sets at
    training seed 0, which have one); and the control's results per data seed, with its counts."""
    ctrl, counts = ir.hand_made(CONTROL), control_counts(CONTROL)
    runs = []
    for r in sorted(REG.every, key=lambda r: GROUPS.index(group_of(r))):
        root = ir.IMPROVE_DIR if r.folder == "improve" else ROOT
        by = rr.held_out(root, r.arm)
        ts0 = ir.seed0(root, r.arm)[1]  # the control at the training seed of the run's model
        if len(by) == len(ir.SEEDS):
            vs = ir.hand_made(CONTROL, ts0), control_counts(CONTROL, ts0)
            runs.append(against(name_of(r), group_of(r), by, *vs) | {"run": r})
    hand_n = control_counts(BY_HAND)
    hand = {ds: v | {"fa_n": hand_n[ds]} for ds, v in ir.hand_made(BY_HAND).items()}
    others = [against("look-alikes chosen by hand, no agent", "-", hand, ctrl, counts, False)]
    ctrl0, counts0 = ir.hand_made(CONTROL, 0), control_counts(CONTROL, 0)
    for arm in ir.SEED_CHECK:  # submitted at training seed 1: all three at seed 0
        by = ir.finished_test([f"{arm}_t0_d{ds}" for ds in ir.SEEDS])
        if len(by) == len(ir.SEEDS):
            name = f"{arm}'s image sets at training seed 0"
            others.append(against(name, "-", by, ctrl0, counts0))
    return runs, others, {ds: ctrl[ds] | {"fa_n": counts[ds]} for ds in ir.SEEDS}


def signed(x: float, digits: int = 1) -> str:
    """A signed number; a value that rounds to zero has no sign."""
    text = f"{x:+.{digits}f}"
    return text[1:] if float(text) == 0 else text


def span(lo_hi: tuple[float, float]) -> str:
    return f"{signed(lo_hi[0])} to {signed(lo_hi[1])}"


def mean_range(v: list[float]) -> str:
    return f"{signed(st.mean(v))} ({signed(min(v))} to {signed(max(v))})"


def below_zero(lo_hi: tuple[float, float]) -> bool:
    return lo_hi[1] < 0


def listed(names: list[str]) -> str:
    return ", ".join(names) if names else "none"


def ap_above(x: dict) -> float:
    """The mean AP difference above the rule's limit: the AP clause holds at 0 or more."""
    return st.mean(x["d_ap"]) - AP_LIMIT


def run_row(x: dict, margin: float, ap_noise: float) -> str:
    above = ap_above(x)
    near = " (within the noise)" if abs(above) < ap_noise else ""
    return (
        f"| {x['name']} | {x['group']} | {mean_range(x['d_fa'])} | {x['lower']} of 3 | "
        f"{span(x['fa_seeds'])} | {span(x['fa_counts'])} | {signed(st.mean(x['d_ap']), 2)} | "
        f"{span(x['ap_seeds'])} | {('met' if x['ok'] else 'not met') if x['verdict'] else '-'} | "
        f"{'yes' if fa_clause(x['d_fa'], margin) else 'no'} | {signed(above, 2)}{near} |"
    )


def group_rows(runs: list[dict], margin: float) -> list[str]:
    out = []
    for g in GROUPS:
        of = [x for x in runs if x["group"] == g]
        if len(of) < 2:
            continue
        fa = [st.mean(x["d_fa"]) for x in of]
        ap = [st.mean(x["d_ap"]) for x in of]
        out.append(
            f"| {g} | {listed([x['name'] for x in of])} | {sum(x['ok'] for x in of)} of "
            f"{len(of)} | {sum(fa_clause(x['d_fa'], margin) for x in of)} of {len(of)} | "
            f"{mean_range(fa)} | {span(t_interval(fa))} | {mean_range(ap)} | "
            f"{span(t_interval(ap))} |"
        )
    return out


def control_models() -> dict[int, list[dict]]:
    """The control's D_test results per data seed, one per training seed in CONTROL_SEEDS."""
    return {ds: [ir.experiment_b(CONTROL, ds, ts) for ts in CONTROL_SEEDS] for ds in ir.SEEDS}


def against_mean(x: dict, models: dict[int, list[dict]], margin: float = 0.0) -> dict:
    """A scored run's differences and the success rule's verdict against the mean of the
    control's models on each data seed, in place of one model. The run's own models are the
    same. margin: the rule's minimum effect, analysis.MIN_EFFECT for the rule with one."""
    ctrl = {ds: {k: st.mean(m[k] for m in ms) for k in ("mean", "fa")} for ds, ms in models.items()}
    d_fa = [x["by"][ds]["fa"] - ctrl[ds]["fa"] for ds in ir.SEEDS]
    d_ap = [x["by"][ds]["mean"] - ctrl[ds]["mean"] for ds in ir.SEEDS]
    return {"d_fa": d_fa, "d_ap": d_ap, "ok": analysis.success(d_fa, st.mean(d_ap), margin)}


def figures(v: list[float], unit: str = "") -> str:
    return ", ".join(f"{x:.1f}{unit}" for x in v)


def verdict_text(ok: bool, d_fa: list[float], d_ap: list[float]) -> str:
    lower = sum(x < 0 for x in d_fa)
    return (
        f"{'met' if ok else 'not met'} ({signed(st.mean(d_fa))} points of false alarms, fewer "
        f"on {lower} of 3 data seeds; AP {signed(st.mean(d_ap), 2)})"
    )


def mean_section(runs: list[dict]) -> list[str]:
    """The rule read against the mean of the control's models at its training seeds."""
    models = control_models()
    *head, last = (str(t) for t in CONTROL_SEEDS)
    seeds = f"{', '.join(head)} and {last}"
    vs = {x["name"]: against_mean(x, models) for x in runs}
    strict = {x["name"]: against_mean(x, models, analysis.MIN_EFFECT) for x in runs}
    fa = [m["fa"] for ms in models.values() for m in ms]
    pooled = math.sqrt(st.mean(st.variance([m["fa"] for m in ms]) for ms in models.values()))
    changed = [x for x in runs if vs[x["name"]]["ok"] != x["ok"]]
    lines = [
        "## Against the control's mean over its training seeds",
        "",
        "The rule compares a run with one model of the control on each data seed: at the "
        "training seed of the run's model there. The control was trained at training seeds "
        f"{seeds} on every data seed ([seed_queue.sh](../scripts/seed_queue.sh)), so here "
        "each run is compared with the mean of the control's models on that data seed "
        "instead. The runs' own models are the ones above. This shows how much a verdict "
        "hangs on the control's draw; the reports' verdicts stay the rule's, against one "
        "model.",
        "",
        f"| data seed | the control's false alarms at training seeds {seeds} | mean | its AP "
        f"at training seeds {seeds} | mean |",
        "|---|---|---|---|---|",
        *(
            f"| {ds} | {figures([m['fa'] for m in ms], '%')} | "
            f"{st.mean(m['fa'] for m in ms):.1f}% | {figures([m['mean'] for m in ms])} | "
            f"{st.mean(m['mean'] for m in ms):.1f} |"
            for ds, ms in models.items()
        ),
        "",
        f"Over the {len(fa)} models the control's false alarms are {st.mean(fa):.1f}% on "
        f"average ({min(fa):.1f} to {max(fa):.1f}%). Within a data seed the training seeds "
        f"differ by a standard deviation of {pooled:.1f} points (pooled over the data seeds), "
        f"so the mean of {len(CONTROL_SEEDS)} models has a standard error of about "
        f"{pooled / math.sqrt(len(CONTROL_SEEDS)):.1f} points, and one model of about "
        f"{pooled:.1f}.",
        "",
        "| group | runs | met the success rule | met against the control's mean | met the rule "
        "with a minimum effect | false alarms against the control's mean: mean (lowest to "
        "highest run) | AP against the control's mean: mean (lowest to highest run) |",
        "|---|---|---|---|---|---|---|",
    ]
    for g in GROUPS:
        of = [x for x in runs if x["group"] == g]
        if len(of) < 2:
            continue
        lines.append(
            f"| {g} | {listed([x['name'] for x in of])} | {sum(x['ok'] for x in of)} of "
            f"{len(of)} | {sum(vs[x['name']]['ok'] for x in of)} of {len(of)} | "
            f"{sum(strict[x['name']]['ok'] for x in of)} of {len(of)} | "
            f"{mean_range([st.mean(vs[x['name']]['d_fa']) for x in of])} | "
            f"{mean_range([st.mean(vs[x['name']]['d_ap']) for x in of])} |"
        )
    lines += [
        "",
        f"- {sum(v['ok'] for v in vs.values())} of the {len(runs)} runs meet the rule against "
        f"the control's mean, {sum(x['ok'] for x in runs)} against its one model.",
        "- The verdict changes for: "
        + (
            "; ".join(
                f"{x['name']}, {verdict_text(**vs[x['name']])} against the mean, "
                f"{verdict_text(x['ok'], x['d_fa'], x['d_ap'])} against the control's model"
                for x in changed
            )
            if changed
            else "none"
        )
        + ".",
        f"- **The rule with a minimum effect,** fixed on 2026-12-02 before the D_test results "
        "of b11 to b13 and o1 to o3 were read, for those runs and for comparing them with the "
        f"others: against the control's mean, more than {analysis.MIN_EFFECT:.1f} points "
        "fewer false alarms on average and on at least 2 of the 3 data seeds, with a mean AP "
        f"at most 1 point lower. {sum(v['ok'] for v in strict.values())} of the {len(runs)} "
        "runs meet it. Against the mean, the margin turns these runs' verdicts: "
        + listed([x["name"] for x in runs if vs[x["name"]]["ok"] != strict[x["name"]]["ok"]])
        + ".",
        "",
    ]
    return lines


def report() -> list[str]:
    runs, others, ctrl = rows()
    fa_noise, ap_noise = seed_noise("false alarms at 0.25"), seed_noise("AP")
    margin = fa_noise["mean"]
    photos = sorted({c["fa_n"][1] for c in ctrl.values()})
    if len(photos) != 1:
        raise RuntimeError(f"the control's photo counts differ by data seed: {photos}")
    n = photos[0]
    se = st.mean(count_se(x, x) for x in (c["fa_n"] for c in ctrl.values()))
    met = [x for x in runs if x["ok"]]
    not_met = [x for x in runs if not x["ok"]]
    by_seeds = [below_zero(x["fa_seeds"]) for x in runs]
    by_counts = [below_zero(x["fa_counts"]) for x in runs]
    head = (
        "| {} | group | false alarms against the control: mean (lowest to highest data seed) | "
        "data seeds with fewer | 95% interval over the data seeds | 95% interval from the "
        "photo counts | AP against the control | 95% interval over the data seeds | success "
        f"rule | false-alarm clause with a margin of {margin:.1f} | AP above the rule's limit |"
    )
    lines = [
        "# Uncertainty next to the verdicts",
        "",
        "Experiment B's verdicts come from the success rule, fixed before the runs: on D_test, "
        "against the control, fewer false alarms at confidence 0.25 on average and on at "
        "least 2 of the 3 data seeds, with a mean AP at most 1 point lower "
        "([improve.md](improve.md), [rounds.md](rounds.md), [blind.md](blind.md)). This "
        "report changes neither the rule nor a verdict. It adds how uncertain the two "
        "differences behind each verdict are, as far as the stored results allow. Written by "
        "[uncertainty_report.py](../scripts/uncertainty_report.py) from stored results only; "
        "nothing in it is drawn at random.",
        "",
        "## What the stored results allow",
        "",
        f"- **Stored** for every model and data seed: its AP on D_test, and how many of "
        f"D_test's {n} photos without a bear or panda got a detection at 0.25.",
        "- **Not stored** in [evidence/](../evidence/README.md): which photos those were. So "
        "this report has no paired bootstrap over D_test's photos, which would draw the "
        "photos again and score a run and the control on the same draw. That needs each "
        "model's detections per photo. evidence/ leaves predictions out; they are kept on "
        "the machine that ran the experiments (`runs/`, not in git). AP has no interval over "
        "photos here for the same reason.",
        "- **Over the data seeds.** The run's result minus the control's on each of the three "
        "data seeds, then the mean of the three differences +/- 4.303 x their standard "
        "deviation / sqrt(3): Student's t with 2 degrees of freedom. It covers the draw of "
        "real training photos and one training on each. It does not cover another sample of "
        "test photos, and with three values it is wide. A run's images were chosen on data "
        "seed 0 and trained again on all three: on seed 0 at training seed "
        f"{ir.SEED0_TS}, a model the run did not pick, against the control at that training "
        "seed (a1 and a2 at seed 0, their submitted models being of seed 1). The interval "
        "takes the three as exchangeable.",
        "- **From the photo counts.** On one data seed, the run's and the control's numbers "
        f"of photos with a detection, each out of {n}, taken as two independent binomial "
        "samples: the difference has the standard error sqrt(p1 (1 - p1) / n + p2 (1 - p2) "
        "/ n). The interval is the mean difference +/- 1.96 x the mean of the three data "
        "seeds' standard errors. The three seeds' models are scored on the same photos, so "
        "their errors are not independent; the mean of the three standard errors is the "
        "mean difference's error if they move together, the largest it can be. The run's "
        "and the control's samples are not independent either: they are the same photos. If "
        "the two tend to fire on the same photos, as detectors trained on mostly the same "
        "data may, a paired interval is narrower than this one. The counts cannot show "
        "whether they do. For two models with the control's rate this standard error is "
        f"{se:.1f} points, so a difference has to be about {Z975 * se:.1f} points for the "
        "interval to leave out zero.",
        f"- **With a margin of {margin:.1f} points.** The rule's false-alarm clause read "
        f"more strictly: fewer false alarms than the control by more than {margin:.1f} "
        f"points, on average and on at least 2 of the 3 data seeds. {margin:.1f} points is "
        "the training-seed noise of the false alarms at 0.25: the mean absolute difference "
        f"between training seeds 0 and 1 on the same data, over {fa_noise['pairs']} pairs "
        f"of models (largest {fa_noise['max']:.1f}), from [matched_recall.md]"
        "(matched_recall.md#how-much-a-training-seed-alone-moves-each-metric). Two "
        "trainings on the same data are that far apart on average, so on one data seed a "
        "difference from the control that small could come from the training seed alone.",
        "- **AP above the rule's limit.** The mean AP difference plus 1: at 0 or more the "
        "rule's AP clause holds. The same table gives the training-seed noise of AP as "
        f"{ap_noise['mean']:.1f} points ({ap_noise['pairs']} pairs, largest "
        f"{ap_noise['max']:.1f}); a run closer to the limit than that is marked.",
        "- **Not covered by any of this:** how much a run's result would change if the same "
        "agent ran again. A run is one draw of that. The groups' table below has an "
        "interval over each group's runs.",
        "",
        "## Every run",
        "",
        "Differences are the run minus the control, in points; negative false alarms and "
        'positive AP are better. An interval that lies below zero leaves out "no fewer '
        'false alarms".',
        "",
        head.format("run"),
        "|---|---|---|---|---|---|---|---|---|---|---|",
        *(run_row(x, margin, ap_noise["mean"]) for x in runs),
        "",
        f"- {len(met)} of the {len(runs)} runs met the success rule. "
        f"{sum(fa_clause(x['d_fa'], margin) for x in met)} of them still pass its "
        "false-alarm clause with the margin.",
        f"- {len(not_met)} runs did not meet the rule. "
        f"{sum(fa_clause(x['d_fa']) for x in not_met)} of them passed the false-alarm "
        f"clause and failed on AP; {sum(fa_clause(x['d_fa'], margin) for x in not_met)} of "
        f"the {len(not_met)} pass that clause with the margin too.",
        f"- The false-alarm interval over the data seeds lies below zero for "
        f"{sum(by_seeds)} of the {len(runs)} runs, and the interval from the photo counts "
        f"for {sum(by_counts)}. Both do for "
        f"{sum(a and b for a, b in zip(by_seeds, by_counts, strict=True))}.",
        "- Met the rule with an AP within the training-seed noise of the limit: "
        + listed([x["name"] for x in met if ap_above(x) < ap_noise["mean"]])
        + ". Did not meet it, with an AP that close below the limit: "
        + listed([x["name"] for x in not_met if 0 < -ap_above(x) < ap_noise["mean"]])
        + ".",
        f"- The AP interval over the data seeds lies above the limit of {AP_LIMIT:g} for "
        f"{sum(x['ap_seeds'][0] >= AP_LIMIT for x in runs)} of the {len(runs)} runs, and "
        f"below it for {sum(x['ap_seeds'][1] < AP_LIMIT for x in runs)}. For the others "
        "three data seeds do not settle the AP clause either way.",
        "",
        "## Other models",
        "",
        "Not agent runs of their own. The look-alikes chosen by hand have no verdict in the "
        f"reports: the rule is for the agents' runs. {' and '.join(ir.SEED_CHECK)} submitted "
        "models trained at training seed 1, which their rows above are for on data seeds 1 "
        "and 2; here their image sets are trained again at seed 0 on all three data seeds, "
        "against the control at seed 0 ([improve.md](improve.md#training-seed-check)).",
        "",
        head.format("model"),
        "|---|---|---|---|---|---|---|---|---|---|---|",
        *(run_row(x, margin, ap_noise["mean"]) for x in others),
        "",
        "## The groups",
        "",
        "Each group's runs, by the mean of a run's three data seeds. The interval is over "
        "the runs: their mean +/- Student's t x their standard deviation / sqrt(runs). It "
        "takes a group's runs as independent draws of that agent or mode. They share the "
        "control, the test set and the three draws of training photos.",
        "",
        "| group | runs | met the success rule | false-alarm clause with a margin of "
        f"{margin:.1f} | false alarms against the control: mean (lowest to highest run) | "
        "95% interval over the runs | AP against the control: mean (lowest to highest run) | "
        "95% interval over the runs |",
        "|---|---|---|---|---|---|---|---|",
        *group_rows(runs, margin),
        "",
        "The groups are not one planned comparison. Image check v2, workflow mode, the blind "
        "setup and stop rule v2 were each made after earlier runs had been scored on the "
        "same D_test ([README](../README.md#limitations), [blind.md](blind.md)), and these "
        "intervals do not correct for that. Check v3 and the open loop came after them too; "
        "for those six runs a rule with a minimum effect was fixed before their results "
        "(below).",
        "",
        *mean_section(runs),
    ]
    return lines


def main() -> None:
    lines = report()
    (REPORTS_DIR / "uncertainty.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
