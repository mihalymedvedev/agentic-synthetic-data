"""OWLv2 open-vocabulary detector (transformers), on config.DEVICE: MPS on a Mac."""

from __future__ import annotations

import gc
from pathlib import Path

from agentic_synth import config
from agentic_synth.boxes import Box
from agentic_synth.config import hub_pin, load_registry


class Owlv2:
    def __init__(self, repo: str | None = None):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.repo = repo or load_registry()["labeler"]["owlv2"]["hf_repo"]
        pin = hub_pin(self.repo)
        self.device = config.DEVICE
        if self.device == "mps" and not torch.backends.mps.is_available():
            self.device = "cpu"  # no MPS on this Mac
        self.processor = Owlv2Processor.from_pretrained(self.repo, **pin)
        model = Owlv2ForObjectDetection.from_pretrained(self.repo, **pin)
        self.model = model.to(self.device).eval()

    def detect(
        self, image: str | Path, label: str, threshold: float = 0.1
    ) -> list[tuple[float, Box]]:
        """(score, pixel xyxy) for `label`, best first."""
        import torch
        from PIL import Image

        img = Image.open(image).convert("RGB")
        inputs = self.processor(text=[[f"a photo of a {label}"]], images=img, return_tensors="pt")
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        side = max(img.size)  # OWLv2 pads to a square at the bottom/right
        res = self.processor.post_process_grounded_object_detection(
            outputs, threshold=threshold, target_sizes=torch.tensor([[side, side]])
        )[0]
        hits = zip(res["scores"].tolist(), res["boxes"].tolist(), strict=True)
        return sorted(hits, key=lambda h: h[0], reverse=True)

    def detect_many(
        self, image: str | Path, labels: list[str], threshold: float = 0.1
    ) -> list[tuple[float, int, Box]]:
        """(score, index into `labels`, pixel xyxy) for several labels in one pass, best first.
        Each OWLv2 box gets the label it scores highest on; no NMS here."""
        import torch
        from PIL import Image

        img = Image.open(image).convert("RGB")
        texts = [[f"a photo of a {label}" for label in labels]]
        inputs = self.processor(text=texts, images=img, return_tensors="pt")
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        side = max(img.size)
        res = self.processor.post_process_grounded_object_detection(
            outputs, threshold=threshold, target_sizes=torch.tensor([[side, side]])
        )[0]
        hits = zip(
            res["scores"].tolist(), res["labels"].tolist(), res["boxes"].tolist(), strict=True
        )
        return sorted(((s, int(c), b) for s, c, b in hits), key=lambda h: h[0], reverse=True)

    def box_scores(
        self, image: str | Path, labels: list[str], threshold: float = 0.1
    ) -> list[tuple[float, ...]]:
        """Every OWLv2 box's score for each label (the sigmoid OWLv2's post-processing uses),
        for the boxes where one label reaches `threshold`. A box's scores for different labels
        do not depend on each other, so the image check can compare them on the same box."""
        import torch
        from PIL import Image

        img = Image.open(image).convert("RGB")
        texts = [[f"a photo of a {label}" for label in labels]]
        inputs = self.processor(text=texts, images=img, return_tensors="pt")
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        s = outputs.logits[0].sigmoid().float().cpu()  # (boxes, labels)
        keep = s.max(dim=1).values >= threshold
        return [tuple(round(v, 4) for v in row) for row in s[keep].tolist()]

    def best(self, image: str | Path, label: str, threshold: float = 0.1) -> Box | None:
        hits = self.detect(image, label, threshold)
        return hits[0][1] if hits else None

    def close(self) -> None:
        import torch

        del self.model, self.processor
        gc.collect()
        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device.startswith("cuda"):
            torch.cuda.empty_cache()
