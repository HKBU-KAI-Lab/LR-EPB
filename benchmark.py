import argparse
import json
from pathlib import Path

from lrep.options import (
    add_optimizer_options,
    benchmark_settings,
    optimizer_overrides,
    optimizer_settings,
    positive,
)
from lrep.protocol import METHODS, SIZES, architecture


FACTORS = ("vanilla", "cola", "loro")


def measure_one(c, out, weights=None):
    if out.exists():
        raise FileExistsError(out)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to measure a workload")
    if c["kind"] == "decode":
        from benchmarks.decode import measure
    elif c["kind"] == "serve":
        from benchmarks.serve import measure
    else:
        from benchmarks.training import measure
    result = measure(c, weights=weights) if weights else measure(c)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(out)


def main():
    p = argparse.ArgumentParser(description="Measure a single GPU workload.")
    p.add_argument(
        "kind",
        nargs="?",
        default="throughput",
        choices=("throughput", "memory", "serve", "decode"),
    )
    p.add_argument("--size", choices=SIZES, default="60m")
    p.add_argument("--method", choices=METHODS, default="full")
    p.add_argument("--batch", type=positive)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--show", action="store_true", help="Print the resolved settings and exit"
    )
    training = p.add_argument_group("Throughput and memory")
    training.add_argument("--length", type=positive)
    training.add_argument("--accumulation", type=positive)
    training.add_argument("--checkpoint", choices=("base", "ac", "gcp"), default="base")
    training.add_argument("--backend", choices=("math", "flash"), default="math")
    training.add_argument(
        "--short-window",
        action="store_true",
        help="Use shorter timing blocks with paired refresh measurements",
    )
    inference = p.add_argument_group("Serving and decoding")
    inference.add_argument("--path", choices=("direct", "absorbed"), default="direct")
    inference.add_argument("--weights", type=Path, help="Local checkpoint directory")
    fields = add_optimizer_options(p, training=False)
    a = p.parse_args()
    changes = optimizer_overrides(a, fields)
    rank = changes.pop("rank", None)
    c = dict(kind=a.kind, size=a.size, method=a.method, batch=a.batch)
    if rank is not None:
        if a.weights:
            p.error("The checkpoint supplies the model rank")
        c["custom_rank"] = rank
    if a.kind in ("serve", "decode"):
        if changes:
            p.error("Serving and decoding do not use an optimizer")
        if a.length is not None:
            p.error(
                "Serving and decoding use fixed input lengths of 512 and 639 respectively"
            )
        if (
            a.accumulation
            or a.short_window
            or a.checkpoint != "base"
            or a.backend != "math"
        ):
            p.error(
                "Accumulation, timing windows, checkpointing and backend selection apply only to training measurements"
            )
        if a.path == "absorbed" and a.method not in FACTORS:
            p.error("Absorption requires vanilla, cola or loro")
        if rank is not None and a.method not in (*FACTORS, "relora", "sltrain"):
            p.error("Serving rank applies to factorized models only")
        prefill, output = (512, 128) if a.kind == "serve" else (639, 2)
        c.update(
            path=a.path,
            batch=a.batch or 1,
            prefill_length=prefill,
            output_length=output,
            seed=42,
        )
    else:
        if a.weights or a.path != "direct":
            p.error("--weights and --path apply only to serving and decoding")
        if a.checkpoint == "ac" and a.method not in FACTORS:
            p.error("AC requires vanilla, cola or loro")
        length = a.length or 256
        if not 2 <= length <= architecture(a.size)["max_position_embeddings"]:
            p.error("Invalid sequence length")
        c.update(
            length=length,
            checkpoint=a.checkpoint,
            backend=a.backend,
            accumulation=a.accumulation,
            short_window=a.short_window,
        )
        if changes:
            c["options"] = changes
    try:
        settings = benchmark_settings(c)
    except ValueError as exc:
        p.error(str(exc))
    if a.kind in ("throughput", "memory"):
        c.update(batch=settings.batch_size, accumulation=settings.gradient_accumulation)
    if a.show:
        if a.kind in ("throughput", "memory"):
            c.update(
                tokens_per_update=settings.total_batch_size * settings.max_length,
                settings=optimizer_settings(settings),
            )
        print(json.dumps(c, indent=2))
        return
    measure_one(c, a.out or Path("outputs") / f"{a.kind}.json", a.weights)


if __name__ == "__main__":
    main()
