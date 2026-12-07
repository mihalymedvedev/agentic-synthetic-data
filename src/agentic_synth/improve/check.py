"""The check of a generated image meant to have no box (a look-alike), on OWLv2's box scores.

The worker, the evaluation of the check (scripts/check_eval.py) and the tests share these rules.
The last two, caption_problem and set_problem, are about the request for such images, before any
is generated: the server and the workflow's plan check refuse by them.
A box's scores are OWLv2's for "a photo of a bear", "... giant panda" and "... <animal>", where
the animal is the one the image's caption shows.

v1  The check of the first eight data-agent runs (free a1, a2, q1, q2; rounds c1, c2, q1, q2).
    Each box gets its best label of the three. The image is dropped if a box is labelled bear or
    giant panda at >= NEG_DROP (for a red panda only bear counts: OWLv2 mixes red and giant
    pandas), and kept only if a box is labelled the animal at >= NEG_SEEN. The animal was the
    job's subject, so a set of mixed look-alikes asked for "animal" (reports/check.md).
v2  The check of the seven later runs (rounds q3-q5, workflow w1-w4), and the worker's now. Every
    image names its animal. OWLv2 must find it: some box scores it >= NEG_SEEN, whichever label
    wins there. The image is dropped as a bear or giant panda only if OWLv2 scores a box as one
    at >= NEG_DROP and above the animal, and the VLM also answers yes to VLM_QUESTION
    (P(yes) >= VLM_YES). OWLv2 alone called red pandas, wolverines, ruffed lemurs and honey
    badgers bears or giant pandas; the VLM is asked only about the boxes OWLv2 flags.
v3  The check of the next queue's blind runs (check = 3 in configs/runs.toml): v2 for images with
    no box, and two rules more for bear and panda sets, which v1 and v2 checked by OWLv2 alone
    (OWLv2 finds a "giant panda" in a red panda too). Before generation, a caption of such a set
    must not name another animal (positive_problem): 32 images such as "a red panda in a tree",
    asked for as pandas, were trained on with a panda's box in five blind runs. After it, an
    image is kept only if the VLM also answers yes to the set's POSITIVE_QUESTION
    (P(yes) >= VLM_YES), and, for a bear, no to NOT_QUESTION: the VLM takes a giant panda for a
    bear. On 233 images that runs kept (scratch study, 2026-12-02), the two questions dropped
    every giant panda asked for as a bear and every red panda asked for as a panda, and none of
    150 drawn from the images whose captions named no other animal.
"""

from __future__ import annotations

import re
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
# A bear or panda named as the animal of an image with no box. v2 drops an image only if a box
# scores higher as "bear" or "giant panda" than as its animal; for the animal "bear" no box
# does, so the image would be kept and trained on as background. The two classes, OWLv2's
# queries and the bear species Open Images files under "bear"; not every name a bear has.
TARGET_WORDS = frozenset({"bear", "panda", "giant panda", "panda bear", "brown bear",
                          "polar bear", "black bear", "grizzly bear", "grizzly"})  # fmt: skip

# v3: what a bear or panda image must show, for the VLM; and the words a caption of such a set
# must not have. The words are the animals and the likenesses that the runs asked for as look-
# alikes, or that are known to pass for a bear or a giant panda, each a whole word, also in the
# plural. A caption with another animal next to its bear ("a bear chasing a deer") is refused
# too: the box would be the bear's, but the image is no longer about it.
POSITIVE_QUESTION = {
    "bear": "Is there a bear in this picture? A giant panda, a red panda, a koala or a teddy bear "
    "is not a bear.",
    "panda": "Is there a giant panda in this picture? A red panda is not a giant panda.",
}
NOT_QUESTION = {"bear": "Is there a giant panda in this picture?"}  # yes: not a bear image
NOT_TARGET = frozenset({
    "red panda", "lesser panda", "raccoon", "skunk", "lemur", "civet", "binturong", "bearcat",
    "coati", "kinkajou", "wolverine", "badger", "honey badger", "otter", "beaver", "marten",
    "weasel", "tasmanian devil", "koala", "wombat", "sloth", "monkey", "ape", "gorilla",
    "chimpanzee", "orangutan", "dog", "puppy", "cat", "kitten", "wolf", "fox", "coyote",
    "hyena", "cow", "cattle", "bull", "calf", "yak", "buffalo", "bison", "horse", "pony",
    "donkey", "sheep", "goat", "pig", "boar", "deer", "moose", "elk", "squirrel", "rabbit",
    "tiger", "lion", "leopard", "seal", "sea lion", "walrus", "teddy", "toy bear", "toy panda",
    "plush", "stuffed", "doll", "statue", "sculpture", "figurine", "mascot", "costume",
    "cartoon",
})  # fmt: skip
BEAR_KINDS = ("sloth bear",)  # a bear whose name has a NOT_TARGET word: taken out first
# The other class's words: a giant panda is not a bear here, and a bear is not a panda.
OTHER_CLASS = {"bear": ("panda",), "panda": ("bear", "grizzly")}
PANDA_BEAR = "panda bear"  # a giant panda's other name: a panda caption may have it


def _has(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}(s|es)?\b", text) is not None


def positive_problem(caption: str, subject: str) -> str | None:
    """v3: why a caption of a bear or panda set cannot be asked for, or None. It must not name
    another animal or a likeness (NOT_TARGET), nor the other class: "panda" in a bear's caption,
    "bear" in a panda's, except "panda bear"."""
    low = " ".join(caption.lower().replace("-", " ").split())
    named = low
    for kind in BEAR_KINDS:
        named = named.replace(kind, "bear")
    for w in sorted(NOT_TARGET, key=len, reverse=True):
        if _has(named, w):
            return (
                f"the caption names {w!r}, not only a {subject}: {caption!r}. A {subject} image "
                f"gets a {subject}'s box, so its caption shows a {subject} and no other animal"
            )
    rest = named.replace(PANDA_BEAR, "panda") if subject == "panda" else named
    for w in OTHER_CLASS[subject]:
        if _has(rest, w):
            return (
                f"the caption names a {'giant panda' if w == 'panda' else 'bear'}, not a "
                f"{subject}: {caption!r}. Ask for it in a set of its own subject"
            )
    return None


# The animal a text gives as an example of a look-alike's name: in the task text, and in a
# refusal's reason. It is one of D_dev's look-alike kinds, so a blind run, which is not told the
# kinds, gets BLIND_EXAMPLE in its place: an animal that is none of them and no look-alike.
EXAMPLE, BLIND_EXAMPLE = "raccoon", "heron"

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


def not_seen(subject: str) -> str:
    """v3's reason for dropping a bear or panda image that the VLM does not take for one."""
    return f"the VLM does not see a {'giant panda' if subject == 'panda' else subject}"


SEES_PANDA = "the VLM sees a giant panda"  # v3: a bear image that NOT_QUESTION drops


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


def caption_problem(caption: str, animal: str, example: str = EXAMPLE) -> str | None:
    """Why a caption cannot be checked for `animal`, or None: the image prompt is the caption
    alone, so it must name the animal, and the animal must be one OWLv2 can look for.
    `example`: the animal the reason gives as an example of a name."""
    a = animal.strip().lower()
    if not a:
        return "the animal is empty"
    if a in GROUP_WORDS:
        return f"{animal!r} names a group, not an animal; name the animal (e.g. {example})"
    if a in TARGET_WORDS or a.removesuffix("s") in TARGET_WORDS:
        return (
            f"{animal!r} is a bear or panda, and an image with no box must show neither; "
            'ask for it with a box, as subject "bear" or "panda"'
        )
    if a not in caption.lower():
        return f"the caption does not name its animal {animal!r}: {caption!r}"
    return None


def set_problem(
    scenes: Sequence[str], animals: Sequence[str], example: str = EXAMPLE
) -> tuple[str, int, str] | None:
    """Why a set of images with no box cannot be asked for, or None. The set's captions and the
    animals they show must fit: ("scenes", 0, "") if there is no caption, ("animals", 0, "") if
    the animals are neither one per caption nor one for all, ("caption", k, why) for the first
    caption, number k from 0, that caption_problem refuses for its animal. The server's
    generate_images and the workflow's plan check both refuse by this rule, each in its own
    words: the server tells the agent, the plan check the planner."""
    if not scenes:
        return "scenes", 0, ""
    if len(animals) not in (1, len(scenes)):
        return "animals", 0, ""
    for k, caption in enumerate(scenes):
        why = caption_problem(caption, animals[k % len(animals)], example)
        if why:
            return "caption", k, why
    return None
