"""One improve job in its own process: python -m agentic_synth.improve.worker <job dir>.

generate  Z-Image-Turbo (free) or FLUX 3 Klein (layout) images, then the check:
          - bear / panda: kept if OWLv2 finds the animal (score >= 0.3); its boxes are the
            labels (the check Experiment B used for its round-2 sets, scripts/bears_run.py);
          - any other subject: no box. Each image is checked for the animal its caption shows
            (spec["animals"]) with check v2 (improve/check.py): kept if OWLv2 finds the animal,
            dropped if OWLv2 and the VLM both see a bear or giant panda. The first eight runs
            used v1, on the job's subject; the seven later ones used v2 (reports/check.md).
          With spec["check"] = 3 (check v3, the next queue's blind runs) a bear or panda image
          that OWLv2 keeps is also shown to the VLM, and kept only if it answers yes to
          check.POSITIVE_QUESTION for the subject (and, for a bear, no to check.NOT_QUESTION).
train     the start set (Experiment B's real50_synth list) plus the chosen generated sets, with
          Experiment B's recipe (1000 steps, Ultralytics defaults); then the evaluation. The
          model goes to runs/yolo/<jobs folder>_<arm>_<job id>, e.g. improve_a1_t01 or
          rounds_q2_t02, and never into a folder that another job trained into.
analyze   the evaluation of existing weights.
The evaluation: AP per class (Ultralytics val) and the per-image predictions (analysis.py) on
each split in spec["eval_splits"].
"""

from __future__ import annotations

import dataclasses
import json
import random
import sys
import time
import traceback
from pathlib import Path

from agentic_synth.boxes import fit_size, nms_one
from agentic_synth.data.bears import BEARS_DIR, NAMES
from agentic_synth.improve import analysis, check
from agentic_synth.improve.jobs import BASE, ITERS, N_REAL, base_list, write_json

OWL_QUERY = {"bear": "bear", "panda": "giant panda"}
POS_MIN, EXTRA_SCORE = 0.3, 0.3  # a target image needs its animal this sure; further boxes too
NMS_IOU = 0.5


def animal_of(spec: dict, i: int) -> str:
    """What image i of a job without boxes shows: spec["animals"] go with the captions (one
    each, or one for all); jobs from before the tool asked for them use the subject."""
    animals = spec.get("animals") or [spec["subject"]]
    scenes = spec.get("scenes") or [spec["subject"]]
    return animals[(i % len(scenes)) % len(animals)]


def requests(spec: dict) -> list:
    """The generation requests of a job: templates or the agent's scenes for bear and panda;
    the agent's scenes (one caption per image, cycled) for any other subject, each request
    named after the animal its caption shows."""
    from agentic_synth.tools import generate as gen

    subject, n, mode, scenes, seed = (
        spec["subject"],
        spec["n"],
        spec["mode"],
        spec.get("scenes") or [],
        spec["seed"],
    )
    priors = gen.generic_priors(500, seed=0)
    if subject in NAMES:
        reqs = gen.plan_requests(subject, mode, n, seed=seed, scenes=scenes or None, priors=priors)
    else:
        rng = random.Random(f"{subject}|{seed}")
        reqs = []
        for i in range(n):
            prior = rng.choice(priors)
            w, h = fit_size(prior.width, prior.height)
            reqs.append(
                gen.GenRequest(
                    image_id="",
                    mode="free",
                    class_name=animal_of(spec, i),
                    seed=seed * 10_000 + i,
                    width=w,
                    height=h,
                    prompt=scenes[i % len(scenes)],
                )
            )
    return [
        dataclasses.replace(r, image_id=f"{spec['job_id']}_{i:03d}") for i, r in enumerate(reqs)
    ]


class LazyVlm:
    """The VLM for check v2, loaded on its first question: most sets need none."""

    def __init__(self) -> None:
        self.vlm = None

    def p_yes(self, image: Path, question: str = check.VLM_QUESTION) -> float:
        if self.vlm is None:
            from agentic_synth.models.vlm import Vlm

            self.vlm = Vlm()
        return self.vlm.p_yes(image, question)

    def close(self) -> None:
        if self.vlm is not None:
            self.vlm.close()


def keep(d: Path, png: Path, lines: list[str]) -> str:
    link = d / "images" / png.name
    if not link.exists():
        link.symlink_to(png.resolve())
    (d / "labels" / f"{png.stem}.txt").write_text("".join(f"{x}\n" for x in lines))
    return str(link)


def run_generate(d: Path, spec: dict) -> dict:
    from PIL import Image

    from agentic_synth.models.owlv2 import Owlv2
    from agentic_synth.tools import generate as gen

    reqs = requests(spec)
    raw = d / "raw"
    rows = gen.generate_images(reqs, raw, gen.MfluxBackend())
    subject = spec["subject"]
    v3 = spec.get("check") == 3
    (d / "images").mkdir(exist_ok=True)
    (d / "labels").mkdir(exist_ok=True)
    owl = Owlv2()
    kept, dropped, lookalikes, targets = [], [], [], []
    try:
        for r in reqs:
            png = raw / f"{r.image_id}.png"
            if not png.exists():
                continue
            if subject not in NAMES:  # decided below, once OWLv2 is closed
                boxes = owl.box_scores(png, [*check.QUERIES, r.class_name])
                lookalikes.append((png, r.class_name, boxes))
                continue
            hits = nms_one(owl.detect(png, OWL_QUERY[subject], threshold=0.1), NMS_IOU)
            if not hits or hits[0][0] < POS_MIN:
                dropped.append([str(png), f"OWLv2 does not find the {subject}"])
                continue
            w, h = Image.open(png).size
            lines: list[str] = []
            for sc, (x0, y0, x1, y1) in hits:
                if sc < EXTRA_SCORE:
                    break
                x0, x1 = max(0.0, x0) / w, min(w, x1) / w
                y0, y1 = max(0.0, y0) / h, min(h, y1) / h
                lines.append(
                    f"{NAMES.index(subject)} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} "
                    f"{x1 - x0:.6f} {y1 - y0:.6f}"
                )
            if v3:  # decided below by the VLM too, once OWLv2 is closed
                targets.append((png, lines))
            else:
                kept.append(keep(d, png, lines))
    finally:
        owl.close()
    vlm = LazyVlm()
    vlm_p: dict[str, float] = {}
    try:
        for png, lines in targets:
            vlm_p[png.name] = p = vlm.p_yes(png, check.POSITIVE_QUESTION[subject])
            q = check.NOT_QUESTION.get(subject)
            p_not = vlm.p_yes(png, q) if q and p >= check.VLM_YES else 0.0
            if q:
                vlm_p[f"{png.name} not"] = p_not
            if p < check.VLM_YES:
                dropped.append([str(png), check.not_seen(subject)])
            elif p_not >= check.VLM_YES:
                dropped.append([str(png), check.SEES_PANDA])
            else:
                kept.append(keep(d, png, lines))
        for png, animal, boxes in lookalikes:
            why = check.v2(boxes, animal, lambda png=png: vlm.p_yes(png))
            if why:
                dropped.append([str(png), why])
            else:
                kept.append(keep(d, png, []))
    finally:
        vlm.close()
    (d / "kept.txt").write_text("".join(f"{x}\n" for x in kept))
    reasons: dict[str, int] = {}
    for _, why in dropped:
        reasons[why] = reasons.get(why, 0) + 1
    return {
        "n_generated": len(rows),
        "n_kept": len(kept),
        "dropped": reasons,
        "dropped_images": dropped,
        "kept_list": str(d / "kept.txt"),
        "check": "v3" if v3 else "v2",
        **({"vlm_p_yes": vlm_p} if v3 else {}),
        "gen_minutes": sum(r.get("gen_s", 0) for r in rows) / 60,
    }


def evaluate(weights: Path, splits: list[str], d: Path, tag: str) -> dict:
    from agentic_synth.detector import yolo

    out = {}
    for split in splits:
        ap = yolo.evaluate(weights, BEARS_DIR / f"{split}.yaml", f"{tag}_{split}")
        preds = analysis.predict(weights, split)
        (d / f"preds_{split}.json").write_text(json.dumps(preds))
        r = {c: 100 * ap.get(c, (0.0, 0.0))[1] for c in NAMES}
        r["mean"] = sum(r[c] for c in NAMES) / len(NAMES)
        r["ap50"] = {c: 100 * ap.get(c, (0.0, 0.0))[0] for c in NAMES}
        out[split] = r | analysis.summary(preds, analysis.kinds(split))
    return out


def group(d: Path, spec: dict) -> str:
    """The jobs folder and the arm of job d, e.g. improve_a1 or rounds_q2: its training's name is
    <group>_<job id>, and its DuckDB role the group. Before the jobs folder was in the name, the
    rounds-mode runs overwrote the models of runs in runs/improve with the same arm and id."""
    return f"{d.parent.parent.name}_{spec['arm']}"


def claim(out: Path, d: Path) -> None:
    """Mark the model folder out as job d's before d trains into it. ValueError if another job's
    model is there, or one from before the marks; job d run again in its own folder
    (improve_run.ensure) may reuse it."""
    mark, me = out / "job.txt", str(d.resolve())
    if out.exists() and (not mark.exists() or mark.read_text() != me):
        raise ValueError(f"{out} holds another job's model; training would overwrite it")
    out.mkdir(parents=True, exist_ok=True)
    mark.write_text(me)


def log_db(spec: dict, name: str, role: str, res: dict) -> None:
    """A copy of the training's numbers for DuckDB. The job's result does not depend on it: a
    database that is busy or refuses a row is printed to the worker's log, and the trained and
    scored model stays finished."""
    from agentic_synth import db

    for attempt in range(5):
        try:
            con = db.connect()
            break
        except Exception:  # noqa: BLE001 (another process holds the lock; retry)
            time.sleep(5 * (attempt + 1))
    else:
        print("[improve] DuckDB busy, run not logged there", flush=True)
        return
    try:
        run_id = db.new_run(con, "det_improve", spec)
        db.insert_det_run(
            con,
            run_id,
            name,
            role,
            N_REAL,
            spec["data_seed"],
            res["epochs"],
            res["n_images"],
            str(BASE),
            res["weights"],
            60 * res["train_min"],
        )
        for split in spec["eval_splits"]:
            for cls in NAMES:
                r = res[split]
                db.insert_det_ap(con, run_id, name, split, cls, r["ap50"][cls] / 100, r[cls] / 100)
    except Exception:  # noqa: BLE001 (the log is a copy; the model is not failed for it)
        print("[improve] DuckDB: run not logged there\n" + traceback.format_exc(), flush=True)
    finally:
        con.close()


def run_train(d: Path, spec: dict) -> dict:
    from agentic_synth.detector import yolo

    lines = base_list(spec["data_seed"])
    for s in spec["sets"]:
        lines += Path(s).read_text().split()
    lst, yaml = d / "train.txt", d / "data.yaml"
    lst.write_text("\n".join(lines) + "\n")
    yaml.write_text(
        json.dumps(
            {"train": str(lst), "val": str(BEARS_DIR / "dev.txt"), "names": dict(enumerate(NAMES))}
        )
    )
    epochs = yolo.epochs_for(len(lines), spec.get("iters", ITERS))
    role = group(d, spec)
    name = f"{role}_{spec['job_id']}"
    claim(yolo.PROJECT / name, d)
    weights, secs = yolo.train(name, yaml, epochs, start=BASE, val=False, seed=spec["train_seed"])
    res = {
        "weights": str(weights),
        "n_images": len(lines),
        "epochs": epochs,
        "train_min": secs / 60,
    }
    res |= evaluate(weights, spec["eval_splits"], d, name)
    log_db(spec, name, role, res)
    return res


def run_analyze(d: Path, spec: dict) -> dict:
    weights = Path(spec["weights"])
    tag = f"{group(d, spec)}_{spec['job_id']}"
    return {"weights": str(weights)} | evaluate(weights, spec["eval_splits"], d, tag)


def main(job_dir: str) -> None:
    d = Path(job_dir)
    spec = json.loads((d / "spec.json").read_text())
    t0 = time.time()
    try:
        fn = {"generate": run_generate, "train": run_train, "analyze": run_analyze}[spec["kind"]]
        res = fn(d, spec) | {"state": "finished"}
    except Exception:  # noqa: BLE001 (the job fails, the server reports it)
        res = {"state": "failed", "error": traceback.format_exc()[-3000:]}
        print(res["error"], flush=True)
    res["minutes"] = (time.time() - t0) / 60
    write_json(d / "result.json", res)  # whole or not at all: the server reads it as it appears


if __name__ == "__main__":
    main(sys.argv[1])
