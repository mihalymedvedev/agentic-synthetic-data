"""The training recipe a tuner may change: every knob, its range and its default.

The default is the recipe every Experiment B arm used (scripts/bears_run.py, arm real50_neg):
Ultralytics' "auto" optimizer for 2 classes (AdamW, lr0 0.001667, beta1 0.9, no bias warmup),
about 1000 optimizer steps at batch 32, mosaic with its last 10 epochs closed (~260 steps), and the
training list 50 real images per class + 200 real negatives + S + the synthetic negatives.
Spelled out explicitly, it trains exactly as "auto" does.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

BATCH = 32
MOMENTUM = 0.9  # what "auto" sets; AdamW's beta1, SGD's momentum after warmup
MIN_EPOCHS = 2


@dataclass(frozen=True)
class Knob:
    kind: str  # choice | bool | int | float | logfloat
    default: object
    low: float | None = None
    high: float | None = None
    choices: tuple = ()
    help: str = ""

    def describe(self) -> str:
        if self.kind == "choice":
            rng = " | ".join(map(str, self.choices))
        elif self.kind == "bool":
            rng = "true | false"
        else:
            log = " (log scale)" if self.kind == "logfloat" else ""
            rng = f"{self.low:g} … {self.high:g}{log}"
        return f"{rng}; default {self.default}. {self.help}"


SPACE: dict[str, Knob] = {
    "optimizer": Knob("choice", "AdamW", choices=("AdamW", "SGD"),
                      help="AdamW (beta1 0.9) or SGD (momentum 0.9, Nesterov)."),
    "lr0": Knob("logfloat", 0.001667, 1e-4, 2e-2,
                help="Initial learning rate, after a ~100-step warmup."),
    "cos_lr": Knob("bool", False,
                   help="Cosine instead of linear decay; both end at lr0 x 0.01."),
    "steps": Knob("int", 1000, 200, 2000,
                  help="Planned optimizer steps (batch 32), rounded to whole epochs. The learning-"
                       "rate schedule and the mosaic switch-off follow this plan, also if you stop "
                       "the run early."),
    "freeze": Knob("int", 0, 0, 11,
                   help="Freeze the first N layers of the base detector; 11 = the whole backbone."),
    "mosaic": Knob("float", 1.0, 0.0, 1.0, help="Probability of mosaic augmentation."),
    "close_mosaic_steps": Knob("int", 260, 0, 1000,
                               help="The last ~N planned steps train without mosaic (0: never)."),
    "scale": Knob("float", 0.5, 0.0, 0.9, help="Random scale gain, +/-."),
    "mixup": Knob("float", 0.0, 0.0, 0.5, help="Probability of MixUp."),
    "real_repeat": Knob("int", 1, 1, 4,
                        help="List each real bear/panda image this many times (more weight on "
                             "the ~92 real images)."),
    "synth_neg": Knob("bool", True,
                      help="Include the 136 synthetic look-alike animals (no box)."),
    "synth_pos": Knob("bool", False,
                      help="Include 136 more synthetic bears and pandas (free mode)."),
}  # fmt: skip
DEFAULT: dict = {k: v.default for k, v in SPACE.items()}


class ConfigError(ValueError):
    pass


def validate(config: dict | None) -> dict:
    """A full config: the given knobs checked and coerced, the rest at their defaults."""
    config = dict(config or {})
    unknown = sorted(set(config) - set(SPACE))
    if unknown:
        raise ConfigError(f"unknown knob(s) {unknown}; the knobs are {sorted(SPACE)}")
    out = dict(DEFAULT)
    for k, v in config.items():
        knob = SPACE[k]
        if knob.kind == "choice":
            if v not in knob.choices:
                raise ConfigError(f"{k} must be one of {list(knob.choices)}, not {v!r}")
        elif knob.kind == "bool":
            if not isinstance(v, bool):
                raise ConfigError(f"{k} must be true or false, not {v!r}")
        else:
            if isinstance(v, bool) or not isinstance(v, int | float):
                raise ConfigError(f"{k} must be a number, not {v!r}")
            if knob.kind == "int":
                if v != int(v):
                    raise ConfigError(f"{k} must be a whole number, not {v!r}")
                v = int(v)
            else:
                v = float(v)
            if not knob.low <= v <= knob.high:
                raise ConfigError(f"{k} must be in {knob.low:g} … {knob.high:g}, not {v:g}")
        out[k] = v
    return out


def diff(config: dict) -> dict:
    """Only the knobs that differ from the default."""
    return {k: v for k, v in config.items() if DEFAULT.get(k) != v}


def sample(rng: random.Random) -> dict:
    """One random config, every knob independent: uniform, log-uniform for lr0, 50/50 for bools.
    The random-search baseline draws from exactly the space the agent gets."""
    out = {}
    for k, knob in SPACE.items():
        if knob.kind == "choice":
            out[k] = rng.choice(knob.choices)
        elif knob.kind == "bool":
            out[k] = rng.random() < 0.5
        elif knob.kind == "int":
            out[k] = rng.randint(int(knob.low), int(knob.high))
        elif knob.kind == "logfloat":
            out[k] = float(f"{math.exp(rng.uniform(math.log(knob.low), math.log(knob.high))):.3g}")
        else:
            out[k] = round(rng.uniform(knob.low, knob.high), 2)
    return validate(out)


@dataclass(frozen=True)
class Plan:
    epochs: int
    per_epoch: int  # optimizer steps per epoch
    kwargs: dict  # for Ultralytics' train()

    @property
    def steps(self) -> int:
        return self.epochs * self.per_epoch


def plan(config: dict, n_images: int) -> Plan:
    """Epochs and Ultralytics arguments for a config and a training-list length."""
    c = validate(config)
    per_epoch = math.ceil(n_images / BATCH)
    epochs = max(MIN_EPOCHS, round(c["steps"] / per_epoch))
    kwargs = {
        "optimizer": c["optimizer"],
        "lr0": c["lr0"],
        "momentum": MOMENTUM,
        "warmup_bias_lr": 0.0,
        "cos_lr": c["cos_lr"],
        "mosaic": c["mosaic"],
        "close_mosaic": min(epochs, round(c["close_mosaic_steps"] / per_epoch)),
        "scale": c["scale"],
        "mixup": c["mixup"],
    }
    if c["freeze"]:
        kwargs["freeze"] = c["freeze"]
    return Plan(epochs, per_epoch, kwargs)
