"""Edge export of the bear/panda detector: ONNX FP32 and INT8, accuracy and latency on this Mac.

The model is the training supervisor's pick on data seed 0 (runs/tune/final/agent_d0). It runs
YOLO26's one-to-many head (end2end is off in the trained model), so the exported graph outputs
8400 candidate boxes and NMS runs after it, outside the latency figures. INT8 is ONNX
Runtime's static quantization (QDQ, per-channel weights), calibrated on 200 training images of
the same data seed. Accuracy is D_test AP and the look-alike false-alarm rate, measured once per
file (PyTorch on MPS, ONNX on ONNX Runtime's CPU provider). Latency is batch 1 at 640 px,
inference only, on one fixed test image: 20 warm-up runs, then the median and 90th percentile
of 200.

Usage: uv run --extra export python scripts/edge_export.py   -> reports/edge.md
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import statistics
import time
from pathlib import Path

import numpy as np

from agentic_synth import config
from agentic_synth.config import REPORTS_DIR, RUNS_DIR
from agentic_synth.data.bears import BEARS_DIR, NAMES
from agentic_synth.detector.bears_eval import confusion, rates

EDGE_DIR = RUNS_DIR / "edge"
IMGSZ = 640
CALIB_N = 200
HEAD = "/model.23/"  # the detection head's node names in the exported graph


def best_weights() -> Path:
    r = json.loads((RUNS_DIR / "tune" / "final" / "agent_d0" / "result.json").read_text())
    return Path(r["weights"])


def letterbox(path: Path) -> np.ndarray:
    """The image as the exported model takes it: 640x640 letterbox, RGB, 0-1, NCHW float32."""
    import cv2
    from ultralytics.data.augment import LetterBox

    img = LetterBox((IMGSZ, IMGSZ), auto=False)(image=cv2.imread(str(path)))
    return np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255


def export(weights: Path) -> dict[str, Path]:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quant_pre_process,
        quantize_static,
    )
    from ultralytics import YOLO

    EDGE_DIR.mkdir(parents=True, exist_ok=True)
    pt = EDGE_DIR / "bears.pt"
    shutil.copy(weights, pt)
    onnx = Path(YOLO(str(pt)).export(format="onnx", imgsz=IMGSZ, simplify=True, dynamic=False))
    fp32 = EDGE_DIR / "bears_fp32.onnx"
    onnx.replace(fp32)
    pre = EDGE_DIR / "bears_fp32_pre.onnx"
    quant_pre_process(str(fp32), str(pre))
    train = (BEARS_DIR / "arm_real50_neg_s0.txt").read_text().split()
    calib = random.Random(0).sample(train, CALIB_N)

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.it = iter(calib)

        def get_next(self) -> dict | None:
            p = next(self.it, None)
            return None if p is None else {"images": letterbox(Path(p))}

    import onnx as onnx_lib

    head = [n.name for n in onnx_lib.load(str(pre)).graph.node if n.name.startswith(HEAD)]
    out = {"pt": pt, "fp32": fp32}
    for tag, exclude in (("int8", []), ("int8_head_fp32", head)):
        path = EDGE_DIR / f"bears_{tag}.onnx"
        quantize_static(
            str(pre),
            str(path),
            Reader(),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=exclude,
        )
        out[tag] = path
    return out


def accuracy(path: Path) -> dict[str, float]:
    from ultralytics import YOLO

    from agentic_synth.detector.yolo import per_class_ap

    dev = config.DEVICE if path.suffix == ".pt" else "cpu"
    r = YOLO(str(path), task="detect").val(
        data=str(BEARS_DIR / "test.yaml"),
        imgsz=IMGSZ,
        batch=1,
        rect=False,
        device=dev,
        plots=False,
        verbose=False,
        project=str(EDGE_DIR / "val"),
        name=path.stem,
        exist_ok=True,
    )
    ap = per_class_ap(r.box.all_ap, r.box.ap_class_index, r.names)
    conf = confusion(path, "test", device=dev)
    return {"ap": 100 * sum(ap[c][1] for c in NAMES) / len(NAMES)} | rates(conf)


def timed(run, n: int = 200, warm: int = 20) -> tuple[float, float]:
    for _ in range(warm):
        run()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        run()
        ts.append(1000 * (time.perf_counter() - t0))
    return statistics.median(ts), statistics.quantiles(ts, n=10)[-1]


def ort_latency(path: Path, provider: str, threads: int | None, x: np.ndarray) -> dict:
    import onnxruntime as ort

    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    prov = (
        [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"})]
        if provider == "coreml"
        else []
    ) + ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(path), so, providers=prov)
    name = sess.get_inputs()[0].name
    med, p90 = timed(lambda: sess.run(None, {name: x}))
    return {"median": med, "p90": p90}


def torch_latency(path: Path, device: str, x: np.ndarray) -> dict:
    import torch
    from ultralytics import YOLO

    model = YOLO(str(path)).model.to(device).float().eval()
    t = torch.from_numpy(x).to(device)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)

    def run() -> None:
        with torch.inference_mode():
            model(t)
        sync()

    med, p90 = timed(run)
    return {"median": med, "p90": p90}


ROWS = (  # (file, label, runtime label, kind, provider/device, threads)
    ("pt", "PyTorch FP32", "MPS (GPU)", "torch", "mps", None),
    ("pt", "PyTorch FP32", "CPU", "torch", "cpu", None),
    ("fp32", "ONNX FP32", "ONNX Runtime, CPU, all cores", "ort", "cpu", None),
    ("fp32", "ONNX FP32", "ONNX Runtime, CPU, 1 thread", "ort", "cpu", 1),
    ("fp32", "ONNX FP32", "ONNX Runtime, CoreML provider", "ort", "coreml", None),
    ("int8", "ONNX INT8", "ONNX Runtime, CPU, all cores", "ort", "cpu", None),
    ("int8", "ONNX INT8", "ONNX Runtime, CPU, 1 thread", "ort", "cpu", 1),
    ("int8_head_fp32", "ONNX INT8, head in FP32", "ONNX Runtime, CPU, all cores", "ort", "cpu",
     None),
    ("int8_head_fp32", "ONNX INT8, head in FP32", "ONNX Runtime, CPU, 1 thread", "ort", "cpu", 1),
)  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weights", type=Path, default=None)
    args = p.parse_args()
    files = export(args.weights or best_weights())
    acc = {k: accuracy(v) for k, v in files.items()}
    x = letterbox(Path((BEARS_DIR / "test.txt").read_text().split()[0]))
    rows = []
    for key, label, runtime, kind, where, threads in ROWS:
        lat = (
            torch_latency(files[key], where, x)
            if kind == "torch"
            else ort_latency(files[key], where, threads, x)
        )
        rows.append(
            {"file": key, "model": label, "runtime": runtime, "mb": files[key].stat().st_size / 1e6}
            | acc[key]
            | lat
        )
        print(rows[-1], flush=True)
    (EDGE_DIR / "edge.json").write_text(json.dumps(rows, indent=1))
    lines = [
        "# Edge export: the bear/panda detector as ONNX FP32 and INT8",
        "",
        "The training supervisor's recipe, data seed 0 (D_test AP 58.9 in reports/tune.md, "
        "measured there with rectangular batches). Measured on an Apple M3 Max. D_test: "
        "AP50-95 x 100 over bear and panda, 640x640 square input for every format; "
        "look-alikes: share of D_test images without a bear or panda that get a detection "
        "at confidence 0.25. Latency: batch 1, inference only, median (90th percentile) of "
        "200 runs.",
        "",
        "| model | runtime | file, MB | D_test AP | look-alikes with a detection | "
        "missed | latency, ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['runtime']} | {r['mb']:.1f} | {r['ap']:.1f} | "
            f"{r['fa']:.1f}% | {r['missed']:.1f}% | {r['median']:.1f} "
            f"({r['p90']:.1f}) |"
        )
    (REPORTS_DIR / "edge.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
