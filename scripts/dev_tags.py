"""Day 5: tag every target object in D_dev once, for analyze_failures (cached, resumable).

Usage: uv run python scripts/dev_tags.py      # ~2,900 VLM answers, ~40 min
"""

from __future__ import annotations

from collections import Counter

from agentic_synth.models.vlm import Vlm
from agentic_synth.tools import failures as fl
from agentic_synth.tools.generate import class_names


def main() -> None:
    objects = fl.dev_objects(class_names())
    print(
        f"[tags] {len(objects)} target objects in D_dev:",
        dict(Counter(o["class_name"] for o in objects)),
        flush=True,
    )
    vlm = Vlm()
    tags = fl.tag_objects(vlm, objects)
    vlm.close()
    for cls in sorted({o["class_name"] for o in objects}):
        objs = [o for o in objects if o["class_name"] == cls]
        extra = fl.vlm_tag_sets(objs, tags)
        counts = Counter(t for o in objs for t in o["tags"] + extra[o["key"]])
        print(f"[tags] {cls} ({len(objs)}): {dict(counts.most_common())}", flush=True)


if __name__ == "__main__":
    main()
