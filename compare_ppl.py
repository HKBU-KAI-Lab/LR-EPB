import argparse
import json
import math
from pathlib import Path
from decimal import Decimal


def endpoint(folder):
    run = json.loads((folder / "recipe.json").read_bytes())
    metrics = json.loads((folder / "metrics.jsonl").read_text().splitlines()[-1])
    snapshots = list(folder.glob("*/checkpoint.json"))
    if len(snapshots) != 1:
        raise ValueError(f"Expected one final checkpoint in {folder}")
    meta = json.loads(snapshots[0].read_bytes())
    if (
        meta.get("step") != metrics["updates"]
        or meta["id"] != snapshots[0].parent.name
        or any(run[k] != meta[k] for k in ("size", "method", "corpus", "budget"))
    ):
        raise ValueError(f"Inconsistent run metadata in {folder}")
    if not math.isfinite(metrics["ppl"]) or metrics["ppl"] <= 0:
        raise ValueError(f"Invalid perplexity in {folder}")
    if "measured_flops" in meta and meta["measured_flops"] != metrics["flops"]:
        raise ValueError(f"Inconsistent FLOP counts in {folder}")
    if run["budget"] == "flops":
        reached = metrics["flops"] >= run["max_train_flops"]
    else:
        reached = metrics["updates"] >= run["num_training_steps"]
    return run, dict(
        ppl=metrics["ppl"],
        updates=metrics["updates"],
        flops=metrics["flops"],
        target_reached=reached,
    )


def compare(first, second):
    a, x = endpoint(first)
    b, y = endpoint(second)
    if (a["budget"], b["budget"]) != ("tokens", "flops"):
        raise ValueError("Provide a token run followed by a FLOP run")
    if any(
        a.get(k) != b.get(k)
        for k in ("corpus", "size", "method", "rank", "alice_rank", "validation_sha256")
    ):
        raise ValueError("Use matching models and validation data")
    return dict(
        size=a["size"],
        method=a["method"],
        corpus=a["corpus"],
        tokens=x,
        flops=y,
        delta_ppl=float(Decimal(str(y["ppl"])) - Decimal(str(x["ppl"]))),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Compare two measured validation endpoints."
    )
    p.add_argument("tokens", type=Path)
    p.add_argument("flops", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.tokens, args.flops), indent=2))
