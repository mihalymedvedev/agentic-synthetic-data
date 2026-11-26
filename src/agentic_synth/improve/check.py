"""The check of a generated image meant to have no box (a look-alike), on OWLv2's box scores.

The worker, the evaluation of the check (scripts/check_eval.py) and the tests share these rules.
A box's scores are OWLv2's for "a photo of a bear", "... giant panda" and "... <animal>", where
the animal is the one the image's caption shows.

v1  The check the runs in this repo used. Each box gets its best label of the three. The image is
    dropped if a box is labelled bear or giant panda at >= NEG_DROP (for a red panda only bear
    counts: OWLv2 mixes red and giant pandas), and kept only if a box is labelled the animal at
    >= NEG_SEEN. The animal was the job's subject, so a set of mixed look-alikes asked for
    "animal" (reports/check.md).
v2  Every image names its animal. OWLv2 must find it: some box scores it >= NEG_SEEN, whichever
    label wins there. The image is dropped as a bear or giant panda only if OWLv2 scores a box as
    one at >= NEG_DROP and above the animal, and the VLM also answers yes to VLM_QUESTION
    (P(yes) >= VLM_YES). OWLv2 alone called red pandas, wolverines, ruffed lemurs and honey
    badgers bears or giant pandas; the VLM is asked only about the boxes OWLv2 flags.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

NEG_DROP, NEG_SEEN, VLM_YES = 0.3, 0.2, 0.5
QUERIES = ("bear", "giant panda")  # then the image's animal
VLM_QUESTION = "Is there a bear or a giant panda in this picture?"
SEES_V1 = "OWLv2 sees a bear or giant panda"
SEES_V2 = "OWLv2 and the VLM see a bear or giant panda"
# a set name, not an animal: OWLv2 cannot look for it (v1 dropped most such images)
GROUP_WORDS = frozenset({"animal", "animals", "look-alike", "look-alikes", "lookalike",
                         "look-alike animal", "look-alike animals", "mammal", "mammals",
                         "creature", "creatures", "wildlife"})  # fmt: skip

Scores = Sequence[float]  # (bear, giant panda, animal) for one box


def not_found(animal: str) -> str:
    return f"OWLv2 does not find the {animal}"


def v1(boxes: Sequence[Scores], animal: str) -> str | None:
    """The drop reason under v1, or None if the image is kept. `boxes`: boxes with a score of at
    least 0.1 (OWLv2's post-processing threshold in the runs)."""
    skip_panda = "red panda" in animal.lower()
    best = [(max(range(3), key=lambda j: s[j]), s) for s in boxes]
    if any(i < 2 and not (i == 1 and skip_panda) and s[i] >= NEG_DROP for i, s in best):
        return SEES_V1
    if not any(i == 2 and s[2] >= NEG_SEEN for i, s in best):
        return not_found(animal)
    return None


def flagged(boxes: Sequence[Scores]) -> bool:
    """OWLv2 scores some box as a bear or giant panda, at least NEG_DROP and above the animal."""
    return any(max(b, p) >= NEG_DROP and max(b, p) > a for b, p, a in boxes)


def v2(boxes: Sequence[Scores], animal: str, p_yes: Callable[[], float]) -> str | None:
    """The drop reason under v2, or None if the image is kept. `p_yes` returns the VLM's P(yes)
    for VLM_QUESTION on the image; it is called only when OWLv2 flags a box."""
    if flagged(boxes) and p_yes() >= VLM_YES:
        return SEES_V2
    if not any(a >= NEG_SEEN for _, _, a in boxes):
        return not_found(animal)
    return None


def caption_problem(caption: str, animal: str) -> str | None:
    """Why a caption cannot be checked for `animal`, or None: the image prompt is the caption
    alone, so it must name the animal, and the animal must be one OWLv2 can look for."""
    a = animal.strip().lower()
    if not a:
        return "the animal is empty"
    if a in GROUP_WORDS:
        return f"{animal!r} names a group, not an animal; name the animal (e.g. raccoon)"
    if a not in caption.lower():
        return f"the caption does not name its animal {animal!r}: {caption!r}"
    return None
