"""MCP server: the agent's tools over stdio: generate_images, pseudo_label, judge_images,
train_detector, evaluate and analyze_failures.

The experiment (N real images per class and the data seed: the box priors, the training list and
the baseline) is fixed when the server starts, so the planner cannot pick its own data split. The
tools only reach D_dev; D_test is measured once at the end, outside the agent's tools.

Usage: uv run asd-mcp --n-shot 20 --data-seed 0
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from agentic_synth import db
from agentic_synth.agent.budget import Budget, Spent, refuse, remaining
from agentic_synth.config import DB_PATH
from agentic_synth.data.splits import TARGETS
from agentic_synth.detector.yolo import BASELINE_ROLE
from agentic_synth.tools import failures as fl
from agentic_synth.tools import generate as gen
from agentic_synth.tools import judge as jd
from agentic_synth.tools import label as lb
from agentic_synth.tools import train as tr

MAX_IMAGES_PER_CALL = 100

INSTRUCTIONS = (
    "Tools for improving a few-shot object detector (YOLO26n, COCO) on rare classes with "
    "synthetic images: fire hydrant, stop sign, parking meter. All models run locally; one "
    "image takes roughly 10-40 s, so keep batches small and look at the results before asking "
    "for more. The usual order for a batch: generate_images, then pseudo_label (boxes; drops "
    "images where the object is missing or misplaced), then judge_images (the VLM scores what "
    "is left; only images that pass should be used for training). Then train_detector on the "
    "judged runs (about 25-40 min), which reports the D_dev AP per class next to the baseline "
    "and the baseline's spread over seeds: a change smaller than the spread is noise. "
    "analyze_failures shows where a model misses (recall per condition: small, night, partly "
    "hidden, ...) with words to put in the next scenes, and what its false alarms are."
)
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class GeneratedImage(BaseModel):
    image_id: str
    path: str
    requested_box: list[float] | None  # xyxy pixels; None in free mode. Not a label.


class GenerateResult(BaseModel):
    run_id: str
    folder: str
    n_images: int
    seconds_per_image: float
    images: list[GeneratedImage]


class LabeledImage(BaseModel):
    image_id: str
    kept: bool
    reason: str  # ok | not found | not at the requested box
    iou_requested: float | None  # requested box vs the detected object; None in free mode
    n_target_boxes: int
    n_other_boxes: int  # cars, people, ... labelled so they are not learned as background


class LabelResult(BaseModel):
    run_id: str
    n_images: int
    n_kept: int
    reasons: dict[str, int]
    images: list[LabeledImage]


class JudgedImage(BaseModel):
    image_id: str
    score: float  # product of the six checks
    passed: bool
    weakest: str  # the check that pulled the score down most
    p_present: float
    p_real: float
    p_crop: float
    p_place: float  # nothing strange about where the object is or how big it is
    p_extra: float  # stop sign: lettering not garbled; parking meter: head without the pole
    p_complete: float  # every object of the class has a box
    iou_ground: float  # best IoU of the VLM's own box with a label box of the class
    ground_ok: bool  # the boxes agree (IoU >= 0.7)
    n_dropped: int  # further target boxes removed from the labels: the crop check failed


class JudgeResult(BaseModel):
    run_id: str
    n_judged: int
    n_passed: int
    mean_score: float
    weakest: dict[str, int]  # how often each check was the weakest, over failed images
    images: list[JudgedImage]


class ClassAP(BaseModel):
    class_name: str
    ap50_95: float  # COCO AP on D_dev
    ap50: float
    baseline_ap50_95: float  # the baseline: the same real images, no synthetic ones
    delta: float
    baseline_seed_spread: float  # max - min of the baseline over 3 data seeds: the noise level


class EvalResult(BaseModel):
    model_id: str
    split: str  # always "dev"
    n_shot: int
    seed: int
    baseline_id: str
    classes: list[ClassAP]
    base_classes_map: float | None  # the 77 other classes: watch for forgetting
    baseline_base_classes_map: float | None


class TrainResult(EvalResult):
    n_real: int  # real images with target objects
    n_replay: int  # base-class images mixed in against forgetting
    n_synth: int
    synth_share: float  # synthetic / (synthetic + real)
    n_synth_available: int  # images that passed the judge in the given runs
    epochs: int
    minutes: float


class Slice(BaseModel):
    tag: str
    n: int  # target objects of the class in D_dev with this tag
    recall: float
    hint: str  # words for the next scenes


class MissedExample(BaseModel):
    image: str
    box: list[float]
    tags: list[str]
    description: str  # by the VLM


class FailureReport(BaseModel):
    model_id: str
    class_name: str
    n_objects: int
    n_found: int
    recall: float  # at confidence 0.25, IoU 0.5
    n_false_alarms: int
    slices: list[Slice]  # lowest recall first
    weakest: list[str]  # hints of the slices clearly below the overall recall
    confused_with: dict[str, int]  # missed objects detected as another class
    false_alarms_on: dict[str, int]  # what the most confident false alarms show, per the VLM
    examples: list[MissedExample]  # the largest missed objects


class BudgetStatus(BaseModel):
    text: str
    minutes_left: float | None  # None: no budget set for this server
    images_left: int | None
    trainings_left: int | None


def _nan_to_none(d: dict) -> dict:
    return {k: (None if isinstance(v, float) and v != v else v) for k, v in d.items()}


# The tools that count against the budget and are logged, in the order the server lists them:
# Session's methods of these names. budget_status comes after them, and is neither.
TOOLS = (
    "generate_images",
    "pseudo_label",
    "judge_images",
    "train_detector",
    "evaluate",
    "analyze_failures",
)


@dataclass
class Session:
    """One planner's session with the server: the experiment's settings (build_server's
    arguments), what the session has spent so far, and the tools. A tool is the method of its
    name (TOOLS, budget_status), and its docstring is the description the planner reads, as it
    stands here: its wording, line breaks and indentation are part of the tool surface the runs
    had."""

    n_shot: int
    data_seed: int
    backend_factory: Callable[[], gen.Backend]
    out_root: Path
    db_path: Path | str
    priors: dict[str, list[gen.Prior]] | None
    backgrounds: list[Path] | None
    labeler_factory: Callable[[], lb.Labeler] | None
    judge_factory: Callable[[], jd.Judge] | None
    names: list[str] | None
    trainer: Callable | None
    evaluator: Callable | None
    predictor_factory: Callable[[Path], fl.Predictor] | None
    describer_factory: Callable[[], fl.Vlm] | None
    failure_data: Callable[[], tuple[list[dict], dict, Path]] | None
    budget: Budget | None
    log_calls: bool
    eval_split: str
    start_model: str | None
    base_runs: tuple[str, ...]
    spent: Spent = field(default_factory=Spent)
    run_id: str | None = None  # the "mcp_session" run the calls are logged under
    step: int = 0
    # the budget clock starts at the first tool call: an MCP client may start the server long
    # before its planner does anything
    started: bool = False

    def __post_init__(self) -> None:
        self.baseline_id = self.start_model or f"{BASELINE_ROLE}_n{self.n_shot}_s{self.data_seed}"
        self.base_folders = tuple(self.out_root / r for r in self.base_runs)
        for f in self.base_folders:
            if not (f / "judge.json").exists():
                raise ValueError(f"base run {f} has no judge.json")

    def start_clock(self) -> None:
        if not self.started:
            self.started = True
            self.spent.started = time.time()

    def log_call(self, name: str, args: dict, text: str, is_error: bool, t0: float) -> None:
        con = db.connect(self.db_path)
        try:
            if self.run_id is None:
                cfg = {
                    "n_shot": self.n_shot,
                    "data_seed": self.data_seed,
                    "budget": self.budget.__dict__ if self.budget else None,
                    "eval_split": self.eval_split,
                    "start_model": self.start_model,
                    "base_runs": list(self.base_runs),
                }
                self.run_id = db.new_run(con, "mcp_session", cfg)
            self.step += 1
            row = {
                "step": self.step,
                "kind": "tool",
                "name": name,
                "args": args,
                "result": text[:20000],
                "is_error": is_error,
                "seconds": round(time.time() - t0, 1),
                "minutes": self.spent.minutes(),
            }
            db.insert_agent_step(con, self.run_id, row)
        finally:
            con.close()

    def tracked(self, fn):
        """Budget check before the call, count and log after it."""

        @functools.wraps(fn)
        def inner(**kwargs):
            self.start_clock()
            t0 = time.time()
            why = refuse(self.budget, self.spent, fn.__name__, kwargs) if self.budget else None
            try:
                if why:
                    left = remaining(self.budget, self.spent, False)
                    raise ToolError(f"over budget: {why}. {left}")
                res = fn(**kwargs)
            except ToolError as e:
                if self.log_calls:
                    self.log_call(fn.__name__, kwargs, str(e), True, t0)
                raise
            self.spent.charge(fn.__name__, kwargs)
            if self.log_calls:
                self.log_call(fn.__name__, kwargs, res.model_dump_json(), False, t0)
            return res

        return inner

    def model_of(self, model_id: str) -> dict:
        if model_id in ("", "baseline"):
            model_id = self.baseline_id
        con = db.connect(self.db_path)
        try:
            m = tr.model_row(con, model_id)
        except ValueError as e:
            raise ToolError(f"{e}: use a model_id from train_detector, or 'baseline'") from e
        finally:
            con.close()
        if (m["n_shot"], m["seed"]) != (self.n_shot, self.data_seed):
            raise ToolError(f"{model_id!r} belongs to another experiment (N, seed)")
        return m

    def folder_of(self, run_id: str) -> Path:
        folder = self.out_root / run_id
        if not RUN_ID_RE.match(run_id) or not folder.is_dir() or not lb.sidecars(folder):
            raise ToolError(f"unknown run_id {run_id!r}: use the run_id generate_images returned")
        return folder

    def generate_images(
        self,
        class_name: str,
        mode: str,
        n: int,
        seed: int = 0,
        scenes: list[str] | None = None,
        size: str | None = None,
    ) -> GenerateResult:
        """Generate n synthetic photos of one target class and save them with their metadata.

        class_name: "fire hydrant", "stop sign" or "parking meter".
        mode: "free" (Z-Image-Turbo, text only, no box), "layout" (FLUX 3 Klein, the object is
            placed at a box copied from a real training example) or "insert" (FLUX 3 Klein edit:
            the object is added into a real COCO street photo at such a box).
        n: number of images, 1-100.
        seed: different seeds give different prompts, boxes and images.
        scenes: optional scene descriptions to use instead of the built-in templates, cycled
            over the n images. Plain English, one photo each (place, light, weather, viewpoint,
            the object and its look). Do not write boxes or JSON; the tool adds them.
        size: optional "small", "medium" or "large" (COCO's sizes: under 32 x 32 px, up to
            96 x 96 px, larger, in a 640 px photo). In layout and insert mode it sets the box;
            in free mode it adds words, and the size is not guaranteed. Without it, boxes follow
            the real examples and are never small. Scene words alone do not change a box.

        Returns the run id, the output folder, seconds per image and, per image, its id, path
        and requested box (xyxy pixels; null in free mode). The requested box is not a label.
        """
        # ToolError: a bad argument goes back to the planner as a readable error to correct.
        if not 1 <= n <= MAX_IMAGES_PER_CALL:
            raise ToolError(f"n must be between 1 and {MAX_IMAGES_PER_CALL}, got {n}")
        if class_name not in TARGETS:
            raise ToolError(f"class_name must be one of {TARGETS}, got {class_name!r}")
        try:
            reqs = gen.plan_requests(
                class_name,
                mode,
                n,
                seed,
                scenes=scenes,
                priors=(self.priors or {}).get(class_name),
                backgrounds=self.backgrounds,
                n_shot=self.n_shot,
                data_seed=self.data_seed,
                size=size or None,
            )
        except ValueError as e:
            raise ToolError(str(e)) from e
        con = db.connect(self.db_path)
        try:
            run_id = db.new_run(
                con,
                "gen",
                {
                    "class_name": class_name,
                    "mode": mode,
                    "n": n,
                    "seed": seed,
                    "scenes": scenes,
                    "n_shot": self.n_shot,
                    "data_seed": self.data_seed,
                    "via": "mcp",
                },
            )
            out = self.out_root / run_id
            t0 = time.perf_counter()
            results = gen.generate_images(reqs, out, self.backend_factory(), con, run_id)
            secs = time.perf_counter() - t0
        finally:
            con.close()
        return GenerateResult(
            run_id=run_id,
            folder=str(out),
            n_images=len(results),
            seconds_per_image=round(secs / max(len(results), 1), 1),
            images=[
                GeneratedImage(
                    image_id=r["image_id"],
                    path=r["path"],
                    requested_box=[round(v, 1) for v in r["box"]] if r.get("box") else None,
                )
                for r in results
            ],
        )

    def pseudo_label(self, run_id: str) -> LabelResult:
        """Find and box the objects in the images of one generate_images run.

        The target object must be found by the open-vocabulary detector (OWLv2); in layout and
        insert mode it must also be where it was requested (IoU >= 0.5), otherwise the image is
        dropped. The label is the detected box, not the requested one. Other objects (cars,
        people, ...) get labels from a second detector. Takes about 2-3 s per image.

        Returns per image: kept or not, the reason, the IoU with the requested box and the
        number of boxes.
        """
        folder = self.folder_of(run_id)
        class_names = self.names or gen.class_names()
        labeler = (self.labeler_factory or (lambda: lb.ModelLabeler(class_names)))()
        con = db.connect(self.db_path)
        try:
            label_run = db.new_run(con, "label", {"gen_run": run_id, "base": lb.BASE_LABELER})
            ds = lb.pseudo_label(folder, labeler, class_names, con, label_run)
        finally:
            con.close()
        images = [
            LabeledImage(
                image_id=d["image_id"],
                kept=d["kept"],
                reason=d["reason"],
                iou_requested=None if d["iou_req"] is None else round(d["iou_req"], 3),
                n_target_boxes=sum(b["source"] == "owlv2" for b in d["boxes"]),
                n_other_boxes=sum(b["source"] != "owlv2" for b in d["boxes"]),
            )
            for d in ds
        ]
        reasons = dict(Counter(d["reason"] for d in ds))
        n_kept = sum(d["kept"] for d in ds)
        return LabelResult(
            run_id=run_id, n_images=len(ds), n_kept=n_kept, reasons=reasons, images=images
        )

    def judge_images(self, run_id: str) -> JudgeResult:
        """Score the images pseudo_label kept with the vision-language model (Qwen3.5-9B).

        Six checks, each a probability of "yes": is the object there, is it a real photograph,
        does a crop of the label box show the object, is nothing strange about where the object is
        or how big it is, a class-specific check (stop sign: lettering not garbled; parking
        meter: the box holds the head, not the pole), and does every object of the class have a
        box. The VLM also draws its own box, which must overlap the label (ground_ok). Further
        target boxes whose crop is not the object are removed from the labels first. An image
        passes with score (product of the six) >= 0.15 and that agreement; this matched a
        person's verdict with 85% precision and 89% recall on held-out images. About 7 s per
        image. Run pseudo_label first.

        Returns per image the score, pass flag, the weakest check and each answer, and a count
        of which check failed most often: use it to change the next prompts.
        """
        folder = self.folder_of(run_id)
        if not (folder / "labels.json").exists():
            raise ToolError(f"run pseudo_label on {run_id!r} first")
        judge = (self.judge_factory or _load_vlm)()
        con = db.connect(self.db_path)
        try:
            judge_run = db.new_run(con, "judge", {"gen_run": run_id, "threshold": jd.THRESHOLD})
            js = jd.judge_images(folder, judge, con, judge_run)
        finally:
            con.close()
            if hasattr(judge, "close"):
                judge.close()
        fields = (
            "image_id",
            "score",
            "passed",
            "weakest",
            *jd.PARTS,
            "iou_ground",
            "ground_ok",
            "n_dropped",
        )
        images = [JudgedImage(**{k: j[k] for k in fields}) for j in js]
        return JudgeResult(
            run_id=run_id,
            n_judged=len(js),
            n_passed=sum(j["passed"] for j in js),
            mean_score=round(sum(j["score"] for j in js) / max(len(js), 1), 3),
            weakest=dict(Counter(j["weakest"] for j in js if not j["passed"])),
            images=images,
        )

    def train_detector(
        self, gen_run_ids: list[str], synth_share: float | None = None
    ) -> TrainResult:
        """Fine-tune the detector on the real images plus the synthetic images that passed
        judge_images in the given generation runs, and evaluate it on D_dev.

        Every run starts from the same base weights with the same recipe and 1000 steps, so runs
        differ only in their data. synth_share: the synthetic share among the target-class images
        (synthetic / (synthetic + real)), sampled with the data seed; leave it out to use every
        image that passed. Takes about 25-40 minutes.

        Returns the model id, the AP per target class on D_dev next to the baseline (the same real
        images without synthetic ones) and the baseline's spread over three data seeds (a change
        smaller than that is noise), the AP of the other 77 classes (forgetting), and the counts.
        """
        folders = [self.folder_of(r) for r in gen_run_ids]
        if not folders:
            raise ToolError("give at least one judged generation run")
        try:
            res = tr.train_detector(
                self.db_path,
                folders,
                self.n_shot,
                self.data_seed,
                synth_share,
                trainer=self.trainer or tr.yolo.train,
                evaluator=self.evaluator or tr.yolo.evaluate,
                split=self.eval_split,
                reference=self.start_model,
                base_folders=self.base_folders,
            )
        except ValueError as e:
            raise ToolError(str(e)) from e
        return TrainResult(**_nan_to_none(res))

    def evaluate(self, model_id: str = "") -> EvalResult:
        """AP per target class on D_dev of a trained model, next to the baseline and the
        baseline's spread over three data seeds. model_id "baseline" (or empty) is the baseline."""
        m = self.model_of(model_id)
        reference = self.start_model if self.start_model != m["name"] else None
        evaluator = self.evaluator or tr.yolo.evaluate
        res = tr.evaluate(self.db_path, m["name"], evaluator, self.eval_split, reference)
        return EvalResult(**_nan_to_none(res))

    def analyze_failures(self, model_id: str, class_name: str) -> FailureReport:
        """Where a model misses one class on D_dev, and what to generate next.

        Every target object in D_dev is tagged in advance by its box (small, medium, large, cut
        off by the edge, one of several) and by the VLM (night, snow/rain/fog, partly hidden,
        blurry, unusual look, seen from the side or behind). Returns the recall per tag, lowest
        first, each with words to put in the next scenes; the weakest of these; missed objects
        detected as another class; what the false alarms show; and the largest missed objects,
        described by the VLM. About half a minute. model_id "baseline" is the baseline.
        """
        if class_name not in TARGETS:
            raise ToolError(f"class_name must be one of {TARGETS}, got {class_name!r}")
        m = self.model_of(model_id)
        class_names = self.names or gen.class_names()
        if self.failure_data:
            objects, tags, dev_list = self.failure_data()
        else:
            if not fl.TAGS_PATH.exists():
                raise ToolError("the D_dev tags are missing: run scripts/dev_tags.py once")
            objects, dev_list = fl.dev_objects(class_names), fl.YOLO_DIR / "dev.txt"
            tags = json.loads(fl.TAGS_PATH.read_text())
        predictor = (self.predictor_factory or fl.YoloPredictor)(Path(m["weights"]))
        report = fl.analyze(predictor, class_name, class_names, objects, tags, dev_list)
        vlm = (self.describer_factory or _load_vlm)()
        try:
            report = fl.explain(vlm, report) | {"model_id": m["name"]}
        finally:
            if hasattr(vlm, "close"):
                vlm.close()
        con = db.connect(self.db_path)
        try:
            run = db.new_run(con, "failures", {"model": m["name"], "class_name": class_name})
            db.insert_failure_slices(con, run, report)
        finally:
            con.close()
        fields = FailureReport.model_fields
        return FailureReport(**{k: v for k, v in report.items() if k in fields})

    def budget_status(self) -> BudgetStatus:
        """What is left of the experiment's budget: minutes, generated images, training runs.
        Calls that do not fit are refused; check this before a large batch or a training."""
        self.start_clock()
        if self.budget is None:
            return BudgetStatus(
                text="No budget is set for this server.",
                minutes_left=None,
                images_left=None,
                trainings_left=None,
            )
        budget, spent = self.budget, self.spent
        return BudgetStatus(
            text=remaining(budget, spent, False),
            minutes_left=round(max(budget.minutes - spent.minutes(), 0), 1),
            images_left=budget.images - spent.images,
            trainings_left=budget.trainings - spent.trainings,
        )


def build_server(
    n_shot: int = 20,
    data_seed: int = 0,
    backend_factory: Callable[[], gen.Backend] = gen.MfluxBackend,
    out_root: Path = gen.GEN_DIR,
    db_path: Path | str = DB_PATH,
    priors: dict[str, list[gen.Prior]] | None = None,
    backgrounds: list[Path] | None = None,
    labeler_factory: Callable[[], lb.Labeler] | None = None,
    judge_factory: Callable[[], jd.Judge] | None = None,
    names: list[str] | None = None,
    trainer: Callable | None = None,
    evaluator: Callable | None = None,
    predictor_factory: Callable[[Path], fl.Predictor] | None = None,
    describer_factory: Callable[[], fl.Vlm] | None = None,
    failure_data: Callable[[], tuple[list[dict], dict, Path]] | None = None,
    budget: Budget | None = None,
    log_calls: bool = False,
    eval_split: str = tr.SPLIT,
    start_model: str | None = None,
    base_runs: tuple[str, ...] = (),
) -> MCPServer:
    """budget: refuse calls that do not fit and count what ran (for planners outside the agent
    loop, e.g. Claude Code). log_calls: one agent_steps row per tool call, under one
    "mcp_session" run, so such a planner's run can be read back from DuckDB.
    eval_split: where evaluate and train_detector score (dev_neg5000: D_dev + 5000 images without
    a target). start_model: the model "baseline" stands for, and the reference of every
    comparison. base_runs: judged runs in out_root that every training includes."""
    s = Session(
        n_shot,
        data_seed,
        backend_factory,
        out_root,
        db_path,
        priors,
        backgrounds,
        labeler_factory,
        judge_factory,
        names,
        trainer,
        evaluator,
        predictor_factory,
        describer_factory,
        failure_data,
        budget,
        log_calls,
        eval_split,
        start_model,
        base_runs,
    )
    server = MCPServer(name="agentic-synth", instructions=INSTRUCTIONS)
    for name in TOOLS:
        server.add_tool(s.tracked(getattr(s, name)))
    server.add_tool(s.budget_status)
    return server


def _load_vlm() -> jd.Judge:
    from agentic_synth.models.vlm import Vlm

    return Vlm()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="MCP server (stdio) with the agent's tools.")
    p.add_argument("--n-shot", type=int, default=20)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument(
        "--budget-minutes",
        type=float,
        default=None,
        help="enforce a budget in the server (for planners outside the agent loop)",
    )
    p.add_argument("--budget-images", type=int, default=120)
    p.add_argument("--budget-trainings", type=int, default=3)
    p.add_argument("--log-calls", action="store_true", help="log every tool call to DuckDB")
    p.add_argument(
        "--eval-split",
        default=tr.SPLIT,
        help="evaluation set data/yolo/<split>.yaml, e.g. dev_neg5000",
    )
    p.add_argument(
        "--start-model",
        default=None,
        help='the model "baseline" stands for, and the reference of comparisons',
    )
    p.add_argument(
        "--base-runs",
        nargs="*",
        default=[],
        help="judged runs in runs/gen that every training includes, e.g. judge_pool",
    )
    args = p.parse_args(argv)
    budget = None
    if args.budget_minutes is not None:
        budget = Budget(
            args.budget_minutes,
            args.budget_images,
            args.budget_trainings,
            usd=float("inf"),
            steps=10**9,
        )
    server = build_server(
        args.n_shot,
        args.data_seed,
        budget=budget,
        log_calls=args.log_calls or budget is not None,
        eval_split=args.eval_split,
        start_model=args.start_model,
        base_runs=tuple(args.base_runs),
    )
    server.run("stdio")


if __name__ == "__main__":
    main()
