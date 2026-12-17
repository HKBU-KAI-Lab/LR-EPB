import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .model import build
from .protocol import FORMAT_VERSION, PROJECTIONS, architecture, identifier, recipe


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def legacy_identifier(a, step):
    prefix = "lrep" if a.corpus == "fineweb" else "lrep-c4"
    if hasattr(a, "search_lr"):
        prefix += f"-search-{a.search_lr:g}"
    return f"{prefix}-{a.size}-{a.method}-{a.budget}-step{step:06d}"


def options(a):
    names = {
        "vanilla": ["rank", "lora_alpha", "train_scaling"],
        "loro": ["rank", "lora_alpha", "train_scaling"],
        "relora": ["rank", "lora_alpha", "train_scaling"],
        "sltrain": ["rank", "lora_alpha", "sp_ratio", "train_scaling"],
        "cola": ["rank", "cola_only_lr_act", "cola_lr_act"],
    }
    result = {k: getattr(a, k) for k in names.get(a.method, [])}
    if a.method in names and a.target_modules != PROJECTIONS:
        result["target_modules"] = list(a.target_modules)
    return result


def save(model, a, folder, step, *, measured_flops=None, snapshot=False):
    if type(step) is not int or step < 0:
        raise ValueError("Invalid checkpoint step")
    root = Path(folder)
    if snapshot:
        root = root / "snapshots" / f"{step:06d}"
    path = root / identifier(a)
    path.mkdir(parents=True, exist_ok=False)
    core = getattr(model, "wrapped_model", model)
    target = path / "model.safetensors"
    save_file(
        {k: v.detach().contiguous() for k, v in core.state_dict().items()},
        target,
        metadata={"format": "pt"},
    )
    record = dict(
        format_version=FORMAT_VERSION,
        id=identifier(a),
        size=a.size,
        method=a.method,
        budget=a.budget,
        corpus=a.corpus,
        step=step,
        model=options(a),
        sha256=sha256(target),
    )
    if a.method == "relora" and not next(model.projections()).lora_enabled:
        record["model"]["adapters_active"] = False
    if hasattr(a, "search_lr"):
        record["search_lr"] = a.search_lr
    if measured_flops is not None:
        record["measured_flops"] = measured_flops
    (path / "checkpoint.json").write_text(json.dumps(record, indent=2) + "\n")
    return path


def resolve_metadata(d):
    version = d.get("format_version")
    if type(version) is not int or version not in (1, FORMAT_VERSION):
        raise ValueError("Unsupported checkpoint format")
    step = d.get("step")
    if version == 1 or "step" in d:
        if type(step) is not int or step < 0:
            raise ValueError("Invalid checkpoint step")
    a = recipe(d["size"], d["method"], d["budget"], d["corpus"])
    if "search_lr" in d:
        if (
            a.method != "full"
            or a.corpus != "fineweb"
            or type(d["search_lr"]) not in (int, float)
            or not math.isfinite(d["search_lr"])
            or d["search_lr"] <= 0
        ):
            raise ValueError("Invalid search run")
        a.lr = a.search_lr = d["search_lr"]
    key = legacy_identifier(a, step) if version == 1 else identifier(a)
    if d["id"] != key or d["budget"] != a.budget:
        raise ValueError("Checkpoint identity mismatch")

    if not isinstance(d["model"], dict):
        raise ValueError("Invalid model options")
    saved = d["model"].copy()
    if a.method == "relora":
        active = saved.pop("adapters_active", True)
        if type(active) is not bool:
            raise ValueError("Invalid ReLoRA phase")
        a.relora_full_rank_steps = 0 if active else 1
    if "target_modules" in saved:
        names = saved.pop("target_modules")
        if (
            a.method not in ("vanilla", "loro", "relora", "sltrain", "cola")
            or not isinstance(names, list)
            or not names
            or any(name not in PROJECTIONS for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("Unexpected target modules")
        a.target_modules = names
    if saved.keys() != options(a).keys() - {"target_modules"}:
        raise ValueError("Unexpected model configuration")
    for k, v in saved.items():
        if k == "rank":
            if type(v) is not int or not 1 <= v <= architecture(a.size)["hidden_size"]:
                raise ValueError("Unexpected factor rank")
        elif k in ("train_scaling", "cola_only_lr_act"):
            if type(v) is not bool:
                raise ValueError(f"Invalid option {k}")
        elif k == "cola_lr_act":
            if v not in ("silu", "gelu", "relu"):
                raise ValueError("Unsupported CoLA activation")
        elif type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"Invalid option {k}")
        elif k == "sp_ratio" and v >= 1:
            raise ValueError("Invalid sparse ratio")
        setattr(a, k, v)
    return a


def inspect_checkpoint(path, *, verify=True):
    path = Path(path)
    d = json.loads((path / "checkpoint.json").read_bytes())
    a = resolve_metadata(d)
    target = path / "model.safetensors"
    if not target.is_file():
        raise FileNotFoundError(target)
    if verify and sha256(target) != d["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return d, a


def load_checkpoint(path, device="cpu", dtype=torch.float32):
    _, a = inspect_checkpoint(path)
    sd = load_file(Path(path) / "model.safetensors", device="cpu")
    model, _ = build(a, device="cpu", dtype=dtype)
    core = getattr(model, "wrapped_model", model)
    core.load_state_dict(sd, strict=True, assign=True)
    return model.to(device=device, dtype=dtype).eval()


@torch.inference_mode()
def check(path, device="cpu"):
    model = load_checkpoint(
        path,
        device,
        torch.bfloat16 if str(device).startswith("cuda") else torch.float32,
    )
    ids = torch.tensor([[71, 19, 3, 9, 1]], device=device)
    logits = model(input_ids=ids, use_cache=False).logits
    if logits.shape != (1, 5, 32000) or not torch.isfinite(logits).all():
        raise ValueError("Invalid model output")
    return int(logits[0, -1].argmax())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Save v2 endpoints and load both supported safetensors formats."
    )
    parser.add_argument("path", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check metadata and SHA-256 without loading tensors",
    )
    args = parser.parse_args()
    paths = (
        [args.path]
        if (args.path / "checkpoint.json").exists()
        else sorted(x.parent for x in args.path.glob("*/checkpoint.json"))
    )
    if not paths:
        parser.error("No checkpoint.json found")
    for p in paths:
        if args.verify_only:
            record, _ = inspect_checkpoint(p)
            print(record["id"], record["sha256"], flush=True)
        else:
            print(p.name, "OK", check(p, args.device), flush=True)
