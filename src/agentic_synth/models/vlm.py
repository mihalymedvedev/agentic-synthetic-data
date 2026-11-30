"""The VLM (Qwen3.5-9B, 4-bit, MLX): captions, yes/no questions and box grounding."""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path

from agentic_synth.boxes import Box
from agentic_synth.config import hub_pin, load_registry

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_JSON_RE = re.compile(r"(\[.*\]|\{.*\})", re.DOTALL)
_BBOX_RE = re.compile(
    r'"bbox(?:_2d)?"\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]'
)
YES = ("Yes", "yes", " Yes", " yes", "YES")
NO = ("No", "no", " No", " no", "NO")


def strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def parse_box(text: str, width: int, height: int, scale: str = "rel1000") -> Box | None:
    """First box in a grounding answer, as pixel xyxy.

    Accepts a JSON list or object with a `bbox_2d` / `bbox` field, or a bare [x1, y1, x2, y2].
    `scale="rel1000"` means coordinates on a 0-1000 grid (Qwen3-VL style), `"pixel"` means pixels.
    """
    text = strip_thinking(text).replace("```json", "").replace("```", "")
    m = _JSON_RE.search(text)
    if not m:
        return None
    try:
        data = json.loads(m.group(1))
    except json.JSONDecodeError:
        # several instances can run past max_tokens and cut the JSON list: take the first box
        first_box = _BBOX_RE.search(text)
        if not first_box:
            return None
        data = [[float(v) for v in first_box.groups()]]
    if isinstance(data, dict) or (
        isinstance(data, list) and len(data) == 4 and all(isinstance(v, int | float) for v in data)
    ):
        data = [data]
    if not data:
        return None
    first = data[0]
    if isinstance(first, dict):
        first = first.get("bbox_2d") or first.get("bbox")
    if not (isinstance(first, list) and len(first) == 4):
        return None
    x1, y1, x2, y2 = (float(v) for v in first)
    if scale == "rel1000":
        return [x1 * width / 1000, y1 * height / 1000, x2 * width / 1000, y2 * height / 1000]
    return [x1, y1, x2, y2]


class Vlm:
    def __init__(self, repo: str | None = None):
        from mlx_vlm import load

        self.repo = repo or load_registry()["vlm"]["judge"]["hf_repo"]
        self.model, self.processor = load(self.repo, **hub_pin(self.repo))
        self._yes_no: tuple[list[int], list[int]] | None = None

    def ask(self, image: str | Path, question: str, max_tokens: int = 200) -> str:
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        prompt = apply_chat_template(self.processor, self.model.config, question, num_images=1)
        out = generate(
            self.model,
            self.processor,
            prompt,
            image=[str(image)],
            max_tokens=max_tokens,
            temperature=0.0,
            verbose=False,
        )
        return strip_thinking(getattr(out, "text", out))

    def p_yes(self, image: str | Path, question: str) -> float:
        """VQAScore-style: P(yes) / (P(yes) + P(no)) for the first answer token, in [0, 1]."""
        import mlx.core as mx
        from mlx_vlm import stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template

        if self._yes_no is None:
            tok = getattr(self.processor, "tokenizer", self.processor)
            ids = {w: tok.encode(w, add_special_tokens=False) for w in YES + NO}
            one = {w: v[0] for w, v in ids.items() if len(v) == 1}
            self._yes_no = ([one[w] for w in YES if w in one], [one[w] for w in NO if w in one])
        prompt = apply_chat_template(
            self.processor, self.model.config, question + " Answer yes or no.", num_images=1
        )
        stream = stream_generate(
            self.model, self.processor, prompt, image=[str(image)], max_tokens=1, temperature=0.0
        )
        lp = mx.array(next(iter(stream)).logprobs).reshape(-1)
        yes, no = self._yes_no
        p_yes = mx.exp(lp[mx.array(yes)]).sum().item()
        p_no = mx.exp(lp[mx.array(no)]).sum().item()
        return p_yes / (p_yes + p_no) if p_yes + p_no > 0 else 0.5

    def ground(self, image: str | Path, label: str, width: int, height: int) -> Box | None:
        answer = self.ask(
            image,
            f"Locate the {label} in the image. Output its bounding box as JSON: "
            '[{"bbox_2d": [x1, y1, x2, y2], "label": "' + label + '"}]',
            max_tokens=80,
        )
        return parse_box(answer, width, height)

    def close(self) -> None:
        import mlx.core as mx

        del self.model, self.processor
        gc.collect()
        mx.clear_cache()
