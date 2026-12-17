import json
import math
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "configs"
SIZES = ("60m", "130m", "350m", "1b")
METHODS = (
    "full",
    "sinkgd",
    "galore",
    "golore",
    "fira",
    "alice",
    "apollo",
    "relora",
    "vanilla",
    "sltrain",
    "cola",
    "loro",
)
INTERNAL = {"full": "full-rank", "vanilla": "lorafa"}
PROJECTIONS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
FORMAT_VERSION = 2


def identifier(a):
    prefix = "lrep" if a.corpus == "fineweb" else f"lrep-{a.corpus}"
    key = f"{prefix}-{a.size}-{a.method}-matched-{a.budget}"
    return f"{key}-lr{a.search_lr:g}" if hasattr(a, "search_lr") else key


def recipe(
    size, method, budget="tokens", corpus="fineweb", *, systems=False, **overrides
):
    from .options import resolve_settings

    if size not in SIZES or method not in METHODS:
        raise ValueError("Unknown size or method")
    if budget not in ("tokens", "flops") or corpus not in ("fineweb", "c4", "local"):
        raise ValueError("Unsupported budget or corpus")
    a = resolve_settings(size, method, budget, corpus, overrides)
    if systems:
        a.gradient_accumulation = 1
        a.total_batch_size = a.batch_size
    return a


def progress(a, completed, flops):
    return min(
        1.0,
        flops / a.max_train_flops
        if a.max_train_flops
        else completed / a.num_training_steps,
    )


def multiplier(a, step, used):
    if used < a.warmup_ratio:
        return used / a.warmup_ratio
    v = a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (
        1 + math.cos(math.pi * (used - a.warmup_ratio) / (1 - a.warmup_ratio))
    )
    if (
        a.cycle_length > 0
        and step >= a.cycle_length
        and a.restart_warmup_steps
        and step % a.cycle_length < a.restart_warmup_steps
    ):
        v *= (step % a.cycle_length) / a.restart_warmup_steps
    return v


def architecture(size):
    if size not in SIZES:
        raise ValueError(size)
    return json.loads((CONFIG / f"llama_{size}.json").read_text())
