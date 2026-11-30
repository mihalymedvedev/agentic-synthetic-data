"""The stop rule and the submit rule of the round-based runs (Experiment B), in one place.

Pure functions of D_val results ({"mean": AP50-95 x 100, "fa": false alarms in percent}). No job
folder is read and nothing is imported from the MCP library, so the server, workflow mode and
the report scripts all take the rules from here:
- improve/server.py: round_verdict words each round's report from them (`wait`);
- improve/workflow.py: the loop submits what pick_round picks;
- scripts/rounds_run.py, scripts/blind_report.py: the reports work the verdicts out again.

The first stop rule (v1, fixed before the runs): a round that adds less than STOP_AP points of
AP on D_val and cuts D_val's false alarms by less than STOP_FA points, against the previous
round's model, is the last (stop_rule).

Stop rule v2 (stop = 2 in configs/runs.toml; written after the results of b1 to b5): such a
round, against the best D_val model so far, is a weak round, and the run ends after PATIENCE
weak rounds in a row. The best model (best_on_val): the fewest D_val false alarms among the
models whose D_val AP is at most BEST_AP points below start0's.

The submit rule of workflow mode (pick_round, fixed before the runs): the best of the rounds'
models by the same order, start0 if no round's model is within BEST_AP of start0's AP.

The success rule, which scores a finished run on D_test, is not here: analysis.success.
"""

from __future__ import annotations

from collections.abc import Sequence

STOP_AP, STOP_FA = 1.5, 3.0  # a round that adds less than both is a weak round
PATIENCE = 2  # stop rule v2: the weak rounds in a row that end a run
# The AP tolerance of the best model and of the submit rule, in points below start0's D_val AP.
# The success rule has the same tolerance against the control (analysis.success).
BEST_AP = 1.0


def stop_rule(prev: dict, val: dict) -> bool:
    """The per-round rule, on the D_val results of the model a round is compared with and of the
    round's own: True for a round that adds less than STOP_AP points of AP and cuts the false
    alarms by less than STOP_FA points. Under the first rule such a round is the last; under v2
    it is a weak round."""
    return val["mean"] - prev["mean"] < STOP_AP and prev["fa"] - val["fa"] < STOP_FA


def best_on_val[T](models: Sequence[tuple[T, dict]], start: dict) -> tuple[T, dict] | None:
    """The best of some models by their D_val results. models: (name, D_val result), oldest
    first; start: start0's D_val result. The fewest false alarms among the models whose AP is
    at most BEST_AP points below start0's; of equal ones the higher AP, and of those still
    equal the oldest. None if no model is that near start0's AP."""
    ok = [m for m in models if m[1]["mean"] >= start["mean"] - BEST_AP]
    return min(ok, key=lambda m: (m[1]["fa"], -m[1]["mean"])) if ok else None


def pick_round(rounds: list[dict], start_val: dict) -> dict | None:
    """The round to submit, by the rule fixed before the runs: the fewest D_val false alarms
    among the rounds whose D_val AP is at most BEST_AP points below start0's (of equal ones, the
    higher AP, then the earlier round). rounds: workflow mode's records, each with its "val".
    None if no round is that near: start0 is submitted. The same for a run with stop rule v2,
    whose verdict names this model too (verdicts: "submit")."""
    best = best_on_val([(h, h["val"]) for h in rounds], start_val)
    return best[0] if best else None


def compare(bar: tuple[str, dict], val: dict) -> dict:
    """A round's model against the model the rule measures it with. bar: that model's name and
    D_val result; val: the round's D_val result. gain: the AP added; cut: the points of false
    alarms taken off; weak: stop_rule's answer."""
    return {
        "prev": bar[0],
        "prev_val": bar[1],
        "val": val,
        "gain": val["mean"] - bar[1]["mean"],
        "cut": bar[1]["fa"] - val["fa"],
        "weak": stop_rule(bar[1], val),
    }


def weak_rounds_to_stop(version: int) -> int:
    """The weak rounds in a row that end a run: one under the first rule, PATIENCE under v2."""
    return PATIENCE if version == 2 else 1


def verdicts(rounds: Sequence[tuple[str, dict]], start: dict, version: int) -> list[dict]:
    """The stop rule's verdict on every round of a run. rounds: (model name, D_val result) of
    the finished trainings, oldest first (a failed training is no round); start: start0's D_val
    result; version: 1 or 2.

    Under the first rule a round is compared with the previous round's model (start0 before
    round 1). Under v2 it is compared with the best model so far (best_on_val, start0 among
    them), so a round that made things worse does not lower the bar for the next one.

    Per round, compare's keys and: weak_run (the weak rounds in a row that end with this one),
    stop (the rule ends the run here), best (the best model now, this round's among them) and
    submit (the model to submit if the run ends here: the best of the rounds' models, start0 if
    none is within BEST_AP of start0's AP)."""
    models: list[tuple[str, dict]] = [("start0", start)]
    out, weak_run = [], 0
    for name, val in rounds:
        bar = best_on_val(models, start) if version == 2 else models[-1]
        v = compare(bar, val)  # under v2 start0 is among the models: there is always a best
        weak_run = weak_run + 1 if v["weak"] else 0
        models.append((name, val))
        out.append(
            v
            | {
                "weak_run": weak_run,
                "stop": weak_run >= weak_rounds_to_stop(version),
                "best": best_on_val(models, start)[0],
                "submit": (best_on_val(models[1:], start) or models[0])[0],
            }
        )
    return out
