"""One tuning run in its own process: python -m agentic_synth.tune.worker <run dir>.

Trains with the run's spec (runner.Arm.start writes it), appends one progress line per epoch
(losses, learning rate) and a D_dev point every ~100 steps when spec["curves"], stops after the
current epoch when a "stop" file appears or at spec["stop_epoch"], then scores last.pt on each
split in spec["eval_splits"] and writes result.json. DuckDB gets the run at the end only (short
connection), so nothing holds the database while a tuner reads the run directories.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

from agentic_synth.data.bears import BEARS_DIR, NAMES
from agentic_synth.detector.yolo import PROJECT, common, evaluate, per_class_ap
from agentic_synth.jobrunner import write_json
from agentic_synth.tune import runner, space

BASE = PROJECT / "base" / "weights" / "last.pt"


def score(weights: Path, split: str, tag: str) -> dict:
    from agentic_synth.detector.bears_eval import confusion, rates

    ap = evaluate(weights, BEARS_DIR / f"{split}.yaml", tag)
    out = {c: 100 * ap.get(c, (0.0, 0.0))[1] for c in NAMES}
    out["mean"] = sum(out[c] for c in NAMES) / len(NAMES)
    out["ap50"] = {c: 100 * ap.get(c, (0.0, 0.0))[0] for c in NAMES}
    c = confusion(weights, split)
    return out | rates(c) | {"confusion": c}


def log_db(spec: dict, name: str, weights: Path, secs: float, result: dict) -> None:
    from agentic_synth import db

    for attempt in range(5):
        try:
            con = db.connect()
            break
        except Exception:  # noqa: BLE001 (the lock of another process; retry)
            time.sleep(5 * (attempt + 1))
    else:
        print("[tune] DuckDB busy, run not logged there", flush=True)
        return
    try:
        run_id = db.new_run(con, "det_tune", spec | {"result_state": result["state"]})
        db.insert_det_run(
            con,
            run_id,
            name,
            f"tune_{spec['arm']}",
            runner.N_REAL,
            spec["data_seed"],
            result["epochs_done"],
            spec["n_images"],
            str(BASE),
            str(weights),
            secs,
        )
        for split in spec["eval_splits"]:
            r = result[split]
            for cls in NAMES:
                db.insert_det_ap(con, run_id, name, split, cls, r["ap50"][cls] / 100, r[cls] / 100)
    finally:
        con.close()


def main(run_dir: str) -> None:
    d = Path(run_dir)
    spec = json.loads((d / "spec.json").read_text())
    name = f"tune_{spec['arm']}_{spec['run_id']}"
    progress = (d / "progress.jsonl").open("a")
    t0 = time.time()
    state = {"epoch": 0, "stopped": False}

    def write(rec: dict) -> None:
        progress.write(json.dumps(rec) + "\n")
        progress.flush()

    def on_train_epoch_end(tr) -> None:
        e = tr.epoch + 1
        state["epoch"] = e
        if (d / "stop").exists() or (spec["stop_epoch"] and e >= spec["stop_epoch"]):
            tr.stop = True
            state["stopped"] = e < tr.epochs
        if spec["curves"]:
            tr.args.val = e % spec["val_every_epochs"] == 0 or tr.stop
        losses = {k: round(float(v), 4) for k, v in (tr.tloss or {}).items()}
        write(
            {
                "kind": "epoch",
                "epoch": e,
                "step": e * spec["per_epoch"],
                "lr": round(tr.lr.get("lr/pg0", 0.0), 7),
                "loss": losses,
                "minutes": round((time.time() - t0) / 60, 2),
            }
        )

    def on_fit_epoch_end(tr) -> None:
        e = tr.epoch + 1
        if e != state["epoch"]:  # final_eval() reports best.pt as epoch + 1: not a curve point
            return
        validated = spec["curves"] and (tr.args.val or e >= tr.epochs or tr.stop)
        if validated and tr.metrics:
            m = tr.validator.metrics.box
            ap = per_class_ap(m.all_ap, m.ap_class_index, tr.validator.names)
            per = {c: round(100 * ap.get(c, (0.0, 0.0))[1], 2) for c in NAMES}
            write(
                {
                    "kind": "dev",
                    "epoch": e,
                    "step": e * spec["per_epoch"],
                    "mean": round(sum(per.values()) / len(per), 2),
                    **per,
                    "minutes": round((time.time() - t0) / 60, 2),
                }
            )

    result: dict = {"state": "failed"}
    try:
        lines = runner.train_list(spec["config"], spec["data_seed"])
        lst = d / "train.txt"
        lst.write_text("\n".join(lines) + "\n")
        yaml = d / "data.yaml"
        yaml.write_text(
            json.dumps(
                {
                    "train": str(lst),
                    "val": str(BEARS_DIR / "dev.txt"),
                    "names": dict(enumerate(NAMES)),
                }
            )
        )
        p = space.plan(spec["config"], len(lines))
        assert (p.epochs, p.per_epoch) == (spec["epochs"], spec["per_epoch"])
        from ultralytics import YOLO

        model = YOLO(str(BASE))
        model.add_callback("on_train_epoch_end", on_train_epoch_end)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.train(
            data=str(yaml),
            epochs=p.epochs,
            project=str(PROJECT),
            name=name,
            exist_ok=True,
            seed=spec["train_seed"],
            deterministic=True,
            val=spec["curves"],
            **common(),
            **p.kwargs,
        )
        weights = PROJECT / name / "weights" / "last.pt"
        secs = time.time() - t0
        result = {
            "state": "stopped" if state["stopped"] else "finished",
            "epochs_done": state["epoch"],
            "steps_done": state["epoch"] * p.per_epoch,
            "train_min": round(secs / 60, 2),
            "weights": str(weights),
        }
        for split in spec["eval_splits"]:
            result[split] = score(weights, split, f"{name}_{split}")
        result["total_min"] = round((time.time() - t0) / 60, 2)
        log_db(spec, name, weights, secs, result)
    except Exception as e:  # noqa: BLE001 (a failed run must still leave a result)
        result = {
            "state": "failed",
            "error": f"{type(e).__name__}: {e}",
            "trace": traceback.format_exc()[-4000:],
            "epochs_done": state["epoch"],
            "steps_done": state["epoch"] * spec["per_epoch"],
        }
    # whole or not at all: the server and the scripts read it as it appears
    write_json(d / "result.json", result)
    print(f"[tune] {name}: {result['state']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
