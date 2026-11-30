"""What check v2 changes for the detector. The four Claude Code runs' submitted image sets, with
the look-alikes that v1 dropped and v2 keeps (scripts/check_eval.py), trained again like the
README's rows for these runs: training seed 0, data seeds 0-2, Experiment B's recipe, scored on
D_dev and D_test (runs/improve/final/<run>_t0_d*, runs/rounds/final/<run>_d*).

  lists      runs/checkv2/sets/<run>_<job>/: the look-alikes v2 keeps from each look-alike set
             the run submitted (images linked from the job's raw/, empty labels). Its bear and
             panda sets stay as they are: v2 changes only the check of images without a box.
  train RUN  runs/checkv2/retrain/<RUN>_d0, _d1, _d2: one training each, about 18 min
  val        Ultralytics' validation on D_test for the new models, as scripts/val_metrics.py does
             for the README's models -> runs/checkv2/val/<RUN>_d<k>.json
  curves     D_test again at conf 0.01 for the new models, as scripts/reinfer_test.py does for
             the README's models -> runs/checkv2/curves.json, for false alarms at equal recall
  summary    runs/checkv2/retrain.json: v1 (the README's rows) next to v2, per run; read by
             scripts/check_eval.py report

Usage: uv run python scripts/check_retrain.py lists | train a1 | val | curves | summary
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import check_eval as ce  # noqa: E402
import improve_run as ir  # noqa: E402

from agentic_synth.config import RUNS_DIR  # noqa: E402
from agentic_synth.data.bears import BEARS_DIR, NAMES  # noqa: E402
from agentic_synth.improve.analysis import at_recall, at_threshold  # noqa: E402
from agentic_synth.improve.jobs import ITERS, Arm  # noqa: E402

OUT = RUNS_DIR / "checkv2"
RUNS = ("a1", "a2", "c1", "c2")
SEEDS = (0, 1, 2)
# The runs here trained into runs/yolo/improve_retrain_<run>_d<k>, names no other job used; the
# worker now starts a name with the jobs folder, so a new run trains into checkv2_retrain_*.
ARM = "retrain"


def root_of(run: str) -> Path:
    return RUNS_DIR / ("improve" if run.startswith("a") else "rounds")


def v1_job(run: str, ds: int) -> Path:
    """The README's model for this run and data seed (all at training seed 0)."""
    if run.startswith("a"):
        return RUNS_DIR / "improve" / "final" / f"{run}_t0_d{ds}"
    return RUNS_DIR / "rounds" / "final" / f"{run}_d{ds}"


def step_lists() -> None:
    keeps = ce.v2_keeps(ce.Study())
    for run in RUNS:
        fin = json.loads((root_of(run) / run / "final.json").read_text())
        sets, ids, added = [], [], 0
        for s, sid in zip(fin["sets"], fin["set_ids"], strict=True):
            job = Path(s).parent
            spec = json.loads((job / "spec.json").read_text())
            if spec["subject"] in NAMES:
                sets.append(s)
                ids.append(sid)
                continue
            out = OUT / "sets" / f"{run}_{job.name}"
            (out / "images").mkdir(parents=True, exist_ok=True)
            (out / "labels").mkdir(exist_ok=True)
            kept = []
            for png in sorted((job / "raw").glob("*.png")):
                if not keeps[ce.rel(png)]:
                    continue
                link = out / "images" / png.name
                if not link.exists():
                    link.symlink_to(png.resolve())
                (out / "labels" / f"{png.stem}.txt").write_text("")
                kept.append(str(link))
            (out / "kept.txt").write_text("".join(f"{x}\n" for x in kept))
            before = len(Path(s).read_text().split())
            added += len(kept) - before
            ce.log(f"{run} {job.name} ({spec['subject']}): v1 kept {before}, v2 keeps {len(kept)}")
            sets.append(str(out / "kept.txt"))
            ids.append(f"{sid}v2")
        (OUT / "sets" / f"{run}.json").write_text(
            json.dumps({"sets": sets, "set_ids": ids, "added": added}, indent=1)
        )
        ce.log(f"{run}: {added} more look-alikes than in the submitted sets")


def step_train(run: str) -> None:
    lists = json.loads((OUT / "sets" / f"{run}.json").read_text())
    arm = Arm(ARM, OUT)
    for ds in SEEDS:
        ir.ensure(
            arm,
            f"{run}_d{ds}",
            "train",
            {
                "sets": lists["sets"],
                "set_ids": lists["set_ids"],
                "data_seed": ds,
                "train_seed": 0,
                "eval_splits": ["dev", "test"],
                "iters": ITERS,
            },
        )


def step_val() -> None:
    """P, R, mAP50 and mAP50-95 on D_test with the call scripts/val_metrics.py makes."""
    from ultralytics import YOLO

    from agentic_synth.detector.yolo import common

    shared = {k: v for k, v in common().items() if k not in ("workers", "plots", "verbose")}
    (OUT / "val").mkdir(exist_ok=True)
    for run in RUNS:
        for ds in SEEDS:
            res = json.loads((OUT / ARM / f"{run}_d{ds}" / "result.json").read_text())
            r = YOLO(res["weights"]).val(
                data=str(BEARS_DIR / "test.yaml"),
                plots=False,
                verbose=False,
                project=str(OUT / "_ultralytics"),
                name=f"{run}_d{ds}",
                exist_ok=True,
                **shared,
            )
            rec = {
                "p": float(r.box.mp),
                "r": float(r.box.mr),
                "map50": float(r.box.map50),
                "map50_95": float(r.box.map),
                "stored_mean_ap": res["test"]["mean"],
            }
            (OUT / "val" / f"{run}_d{ds}.json").write_text(json.dumps(rec, indent=1))
            ce.log(f"{run}_d{ds}: {rec}")


def step_curves() -> None:
    import reinfer_test as rt

    from agentic_synth.tools.generate import label_path, read_yolo

    images = [Path(p) for p in (BEARS_DIR / "test.txt").read_text().split()]
    gts = [[[c, b] for c, b in read_yolo(label_path(p))] for p in images]
    out = {}
    for run in RUNS:
        for ds in SEEDS:
            res = json.loads((OUT / ARM / f"{run}_d{ds}" / "result.json").read_text())
            c = rt.curve(gts, rt.predict(Path(res["weights"]), images))
            at = next(p for p in c if p["t"] == 0.25)
            check = {k: [round(res["test"][k], 2), round(at[k], 2)] for k in ("fa", "missed")}
            if any(abs(a - b) > rt.TOL for a, b in check.values()):
                raise SystemExit(
                    f"{run}_d{ds}: at 0.25 the stored result and the curve differ: {check}"
                )
            out[f"{run}_d{ds}"] = {"check_at_0.25": check, "curve": c}
            ce.log(f"{run}_d{ds}: at 0.25 stored and now {check}")
    (OUT / "curves.json").write_text(json.dumps(out, indent=1))
    ce.log(f"wrote {OUT / 'curves.json'}")


def rounded(curve: list[dict]) -> list[dict]:
    """The rounding scripts/matched_recall.py applies before it compares models."""
    return [
        {"t": round(p["t"], 3), "fa": round(p["fa"], 2), "missed": round(p["missed"], 2)}
        for p in curve
    ]


def step_summary() -> None:
    """Per run and data seed, for v1 (the README's models) and v2: false alarms (look-alikes with
    a detection, %) at conf 0.25 and at the control's recall, as scripts/matched_recall.py
    counts them, false alarms on red pandas, and Ultralytics' mAP50-95, mAP50, P and R."""
    val1 = json.loads((RUNS_DIR / "val_metrics" / "summary.json").read_text())
    curves1 = json.loads((RUNS_DIR / "reinfer" / "curves.json").read_text())
    curves2 = json.loads((OUT / "curves.json").read_text())
    ctl = [rounded(curves1[f"bears/real50_pos_s{ds}"]["curve"]) for ds in SEEDS]
    target = [100 - at_threshold(c, 0.25)["missed"] for c in ctl]

    def fa_eq(curve: list[dict], ds: int) -> float:
        m = at_recall(rounded(curve), target[ds])
        return m["fa"] if m else float("nan")

    def red_panda(test: dict) -> float:
        n, of = test["fa_by_kind"]["red panda"]
        return 100 * n / of

    def ultra(v: dict) -> dict:
        """Ultralytics' validation, x 100; P and R at the confidence that maximises F1."""
        return {k: 100 * v[k] for k in ("map50_95", "map50", "p", "r")}

    # The control's false alarms by species, as scripts/bears_run.py stores them.
    la = json.loads((RUNS_DIR / "bears" / "lookalike.json").read_text())
    control = []
    for ds in SEEDS:
        fired = la["fired"][f"bears_real50_pos_s{ds}"].get("Red panda", 0)
        control.append(
            {
                "fa": ir.experiment_b("real50_pos", ds)["fa"],
                "fa_eq": fa_eq(ctl[ds], ds),
                "red_panda": 100 * fired / la["images"]["Red panda"],
                **ultra(val1[f"bears/real50_pos_s{ds}"]),
            }
        )
    out = {"control": {"v1": control}, "target_recall": target}
    for run in RUNS:
        lists = json.loads((OUT / "sets" / f"{run}.json").read_text())
        rows = {"added": lists["added"], "v1": [], "v2": []}
        for ds in SEEDS:
            r1 = json.loads((v1_job(run, ds) / "result.json").read_text())["test"]
            name1 = str(v1_job(run, ds).relative_to(RUNS_DIR))
            rows["v1"].append(
                {
                    "fa": r1["fa"],
                    "fa_eq": fa_eq(curves1[name1]["curve"], ds),
                    "red_panda": red_panda(r1),
                    **ultra(val1[name1]),
                }
            )
            r2 = json.loads((OUT / ARM / f"{run}_d{ds}" / "result.json").read_text())["test"]
            v2 = json.loads((OUT / "val" / f"{run}_d{ds}.json").read_text())
            rows["v2"].append(
                {
                    "fa": r2["fa"],
                    "fa_eq": fa_eq(curves2[f"{run}_d{ds}"]["curve"], ds),
                    "red_panda": red_panda(r2),
                    **ultra(v2),
                }
            )
        out[run] = rows
    (OUT / "retrain.json").write_text(json.dumps(out, indent=1))
    ce.log(f"wrote {OUT / 'retrain.json'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=["lists", "train", "val", "curves", "summary"])
    p.add_argument("run", nargs="?", choices=RUNS)
    a = p.parse_args()
    if a.step == "train":
        if not a.run:
            p.error("train needs a run")
        step_train(a.run)
    else:
        steps = {
            "lists": step_lists,
            "val": step_val,
            "curves": step_curves,
            "summary": step_summary,
        }
        steps[a.step]()


if __name__ == "__main__":
    main()
