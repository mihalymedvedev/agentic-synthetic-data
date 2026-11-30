"""Prompt templates and the box syntax of FLUX 3 Klein.

The templates are the static baseline: random combinations of object, setting, light, viewpoint
and photo style per class. The agent can pass its own scene texts instead; the box syntax is
always added here, so the planner never writes JSON or grid coordinates.

FLUX 3 box syntax (mflux README, BFL docs): the caption tags the element as `<id>`, then a JSON
list of elements follows. Boxes are [top, left, bottom, right] on a 0-1000 grid.
- layout (text to image): {"id", "bbox", "desc"}
- insert (edit of reference image 0): {"id", "from": null, "src_bbox": null, "tgt_bbox", "desc"}
"""

from __future__ import annotations

import json
import random
import re

TAG = "obj_1"

OBJECTS = {
    "fire hydrant": [
        "a red cast-iron fire hydrant",
        "a yellow fire hydrant with a silver cap",
        "a weathered red and white fire hydrant with peeling paint",
        "a short green fire hydrant",
        "a rusty old fire hydrant with a chained cap",
        "a bright blue and white fire hydrant",
    ],
    "stop sign": [
        "a red octagonal stop sign on a metal pole",
        "a faded stop sign with a few stickers on it",
        "a stop sign partly covered by tree branches",
        "a stop sign with a green street name sign above it",
        "a slightly tilted old stop sign",
        "a stop sign on a wooden post",
    ],
    "parking meter": [
        "a grey coin-operated parking meter",
        "a pair of old parking meters side by side",
        "a modern digital parking meter with a small screen",
        "a dented chrome parking meter on a black pole",
        "a green parking meter with a round dial",
        "a row of parking meters along the curb",
    ],
    # Experiment B (new classes). Bear covers the kinds Open Images labels Bear.
    "bear": [
        "a large brown bear",
        "a black bear",
        "a polar bear",
        "a grizzly bear with a hump on its shoulders",
        "a young brown bear cub",
        "a black bear standing on its hind legs",
    ],
    "panda": [
        "a giant panda",
        "a giant panda cub",
        "a giant panda chewing a bamboo stalk",
        "a giant panda lying on its back",
        "a giant panda climbing a tree trunk",
        "a giant panda walking on all fours",
    ],
    # Experiment B hard negatives: the look-alikes of D_test's negative images, never boxed
    "red panda": [
        "a red panda",
        "a red panda on a tree branch",
        "a red panda curled up asleep",
        "a red panda walking along a log",
    ],
    "raccoon": [
        "a raccoon",
        "a raccoon standing on its hind legs",
        "a raccoon climbing over a log",
        "a young raccoon",
    ],
    "skunk": [
        "a striped skunk",
        "a black and white skunk walking through the grass",
        "a skunk with its bushy tail raised",
        "a skunk sniffing the ground",
    ],
    "cow": [
        "a black cow",
        "a black and white dairy cow",
        "a dark brown cow lying down",
        "a shaggy dark highland cow",
    ],
    "teddy bear": [  # "toy" in every phrase: "a large white teddy bear" came out a polar bear
        "a brown plush teddy bear toy",
        "a large stuffed teddy bear toy with a ribbon",
        "a worn old stuffed teddy bear toy sitting upright",
        "a dark brown plush teddy bear toy left on the ground",
    ],
    "dog": [
        "a large black dog",
        "a fluffy dark brown dog",
        "a black and white dog",
        "a big shaggy dog",
    ],
    "cat": [
        "a black and white cat",
        "a black cat",
        "a fluffy grey cat",
        "a dark tabby cat",
    ],
}
LOOKALIKES = ("red panda", "raccoon", "skunk", "cow", "teddy bear", "dog", "cat")

# Bear and panda share one list, so the setting never gives the class away (a panda always in a
# bamboo grove would teach the detector bamboo).
WILD_SETTINGS = [
    "in a zoo enclosure with rocks and a pool",
    "in a forest clearing",
    "on a grassy hillside",
    "on a snowy slope",
    "on a river bank",
    "on a wooden climbing frame in a zoo",
    "among tall trees",
    "on rocky ground",
]

SETTINGS = {
    "fire hydrant": [
        "on a city sidewalk beside parked cars",
        "on a grassy verge in a quiet suburb",
        "next to a brick building on a busy downtown street",
        "at a street corner with a crosswalk",
        "in front of a small corner shop",
        "beside a road lined with snow banks",
    ],
    "stop sign": [
        "at a suburban intersection",
        "at a rural crossroads between fields",
        "on a narrow residential street with parked cars",
        "at a city crossing with traffic lights in the distance",
        "at the exit of a supermarket parking lot",
        "on a quiet road at the edge of a forest",
    ],
    "parking meter": [
        "on a downtown street with parked cars",
        "in front of a row of small shops",
        "along a busy avenue with buses passing",
        "next to a bike rack on the sidewalk",
        "on a quiet side street with old houses",
        "outside a cafe with people at tables",
    ],
    "bear": WILD_SETTINGS,
    "panda": WILD_SETTINGS,
} | dict.fromkeys(LOOKALIKES, WILD_SETTINGS)

LIGHT = [
    "overcast daylight",
    "bright midday sun with hard shadows",
    "golden late-afternoon light",
    "at dusk with the street lights on",
    "at night under orange street lamps",
    "in light rain with wet, reflective pavement",
    "on a snowy winter day",
    "in morning fog",
]

VIEW = [
    "seen from across the street",
    "at eye level from the sidewalk",
    "from a low angle",
    "in a wide street scene with people walking by",
    "from a car window, slightly tilted",
    "partly hidden behind a parked car",
]

# Free mode has no box, so size comes from the text.
SIZE = [
    "small in the frame, seen from a distance",
    "at medium distance",
    "large in the frame, close-up",
]

STYLE = [
    "Amateur snapshot.",
    "Smartphone photo.",
    "35mm street photograph.",
    "Casual photo, slightly soft focus.",
]

# Light, viewpoint and style for animals; the street lists above stay as they were, so the
# street classes keep their prompts.
ANIMAL_LIGHT = [
    "overcast daylight",
    "bright midday sun",
    "golden late-afternoon light",
    "soft morning light",
    "in light rain",
    "on a snowy winter day",
    "in morning fog",
    "in dappled shade under trees",
]

ANIMAL_VIEW = [
    "seen from a distance",
    "at eye level",
    "from a low angle",
    "in a wide shot of its surroundings",
    "partly hidden behind branches",
    "seen through the glass of a zoo enclosure",
]

ANIMAL_STYLE = [
    "Amateur snapshot.",
    "Smartphone photo.",
    "Wildlife photograph with a telephoto lens.",
    "Casual zoo visitor photo, slightly soft focus.",
]

ANIMALS = ("bear", "panda", *LOOKALIKES)


def template_scene(class_name: str, rng: random.Random, size: bool = False) -> tuple[str, str]:
    """(object phrase, full scene caption) from the templates."""
    animal = class_name in ANIMALS
    light, view, style = (
        (ANIMAL_LIGHT, ANIMAL_VIEW, ANIMAL_STYLE) if animal else (LIGHT, VIEW, STYLE)
    )
    obj = rng.choice(OBJECTS[class_name])
    parts = [rng.choice(SETTINGS[class_name]), rng.choice(light), rng.choice(view)]
    if size:
        parts.append(rng.choice(SIZE))
    return obj, f"A photo of {obj} {parts[0]}, {', '.join(parts[1:])}. {rng.choice(style)}"


def tag_object(scene: str, class_name: str, tag: str = TAG) -> str:
    """Tag the first mention of the class in the caption, or add a sentence that names it."""
    tagged, n = re.subn(rf"({re.escape(class_name)}s?)", rf"\1 <{tag}>", scene, count=1, flags=re.I)
    return tagged if n else f"{scene.rstrip()} A {class_name} <{tag}> is in the scene."


# Free mode with a requested size: no box, so the size goes into the words.
SIZE_WORDS = {
    "small": "The {c} is small and far away, a tiny part of the frame.",
    "medium": "The {c} is at a medium distance.",
    "large": "The {c} is close up and large in the frame.",
}


def free_prompt(
    class_name: str, rng: random.Random, scene: str | None = None, size: str | None = None
) -> str:
    text = scene if scene else template_scene(class_name, rng, size=size is None)[1]
    return f"{text} {SIZE_WORDS[size].format(c=class_name)}" if size else text


def layout_prompt(
    class_name: str, grid: list[int], rng: random.Random, scene: str | None = None
) -> str:
    if scene:
        caption, desc = scene, f"A {class_name}, clearly visible."
    else:
        obj, caption = template_scene(class_name, rng)
        desc = obj[0].upper() + obj[1:] + "."
    element = [{"id": TAG, "bbox": grid, "desc": desc}]
    return f"{tag_object(caption, class_name)} {json.dumps(element)}"


def insert_prompt(
    class_name: str, grid: list[int], rng: random.Random, scene: str | None = None
) -> str:
    obj = rng.choice(OBJECTS[class_name])
    instruction = (
        f"In <ref_image_0>, add {obj} <{TAG}> standing on the ground, matching the photo's "
        "lighting, perspective and grain. Keep everything else in the photo unchanged."
    )
    if scene:
        instruction += f" {scene}"
    element = [
        {
            "id": TAG,
            "from": None,
            "src_bbox": None,
            "tgt_bbox": grid,
            "desc": obj[0].upper() + obj[1:] + ".",
        }
    ]
    return f"{instruction} {json.dumps(element)}"


def elements(prompt: str) -> list[dict]:
    """The JSON element list at the end of a FLUX 3 prompt ([] if there is none)."""
    start = prompt.rfind(" [{")
    return json.loads(prompt[start + 1 :]) if start >= 0 else []
