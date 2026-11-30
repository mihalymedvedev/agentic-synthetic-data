"""Day-0 smoke test: the VLM judge and the open-vocabulary labeller load and answer on one image.

Usage: uv run python scripts/archive/smoke_models.py IMAGE [--label "fire hydrant"]
Loads one model at a time and frees it before the next, as the agent tools will.
"""

from __future__ import annotations

import argparse
import gc
import time

from PIL import Image

from agentic_synth.config import DEVICE, hub_pin, load_registry


def smoke_vlm(repo: str, image_path: str, label: str) -> None:
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    t0 = time.perf_counter()
    model, processor = load(repo, **hub_pin(repo))
    t_load = time.perf_counter() - t0
    question = (
        f"Is there a {label} in this image? Answer yes or no, then one sentence on how "
        "realistic the photo looks."
    )
    prompt = apply_chat_template(processor, model.config, question, num_images=1)
    t0 = time.perf_counter()
    out = generate(model, processor, prompt, image=[image_path], max_tokens=60, verbose=False)
    text = getattr(out, "text", out)
    print(f"[vlm] {repo}: load {t_load:.1f} s, answer {time.perf_counter() - t0:.1f} s")
    print(f"[vlm] peak MLX memory {mx.get_peak_memory() / 1e9:.1f} GB")
    print(f"[vlm] -> {text.strip()}")
    del model, processor
    gc.collect()
    mx.clear_cache()


def smoke_owlv2(repo: str, image_path: str, label: str) -> None:
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    device = "cpu" if DEVICE == "mps" and not torch.backends.mps.is_available() else DEVICE
    t0 = time.perf_counter()
    processor = Owlv2Processor.from_pretrained(repo, **hub_pin(repo))
    model = Owlv2ForObjectDetection.from_pretrained(repo, **hub_pin(repo)).to(device).eval()
    t_load = time.perf_counter() - t0
    image = Image.open(image_path).convert("RGB")
    inputs = processor(text=[[f"a photo of a {label}"]], images=image, return_tensors="pt")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model(**inputs)
    # OWLv2 pads to a square: boxes are relative to the padded image.
    side = max(image.size)
    result = processor.post_process_grounded_object_detection(
        outputs, threshold=0.2, target_sizes=torch.tensor([[side, side]])
    )[0]
    print(f"[owlv2] {device}: load {t_load:.1f} s, forward {time.perf_counter() - t0:.2f} s")
    for score, box in zip(result["scores"].tolist(), result["boxes"].tolist(), strict=True):
        print(f"[owlv2] {label}: score {score:.2f}, box {[round(b) for b in box]}")
    if len(result["scores"]) == 0:
        print(f"[owlv2] no {label} above 0.2")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--label", default="fire hydrant")
    args = p.parse_args()
    reg = load_registry()
    smoke_vlm(reg["vlm"]["judge"]["hf_repo"], args.image, args.label)
    smoke_owlv2(reg["labeler"]["owlv2"]["hf_repo"], args.image, args.label)


if __name__ == "__main__":
    main()
