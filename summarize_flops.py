import argparse
import csv
import json
import sys
from pathlib import Path


def rows(root):
    paths = sorted(root.rglob("flops.json"))
    if not paths:
        raise FileNotFoundError(f"No flops.json under {root}")
    for path in paths:
        report = json.loads(path.read_text())
        recipe = json.loads(path.with_name("recipe.json").read_text())
        for phase, p in report["phases"].items():
            refreshes = [
                sample["alice_refresh_flops"]
                for sample in p["samples"]
                if "alice_refresh_flops" in sample
            ]
            yield dict(
                run=path.parent.relative_to(root).as_posix(),
                size=recipe["size"],
                method=recipe["method"],
                budget=recipe["budget"],
                corpus=recipe["corpus"],
                world_size=report["world_size"],
                phase=phase,
                updates=p["updates"],
                sampled=len(p["samples"]),
                ordinary_flops=p["ordinary_flops"],
                event=next(
                    (
                        s["operation"]
                        for s in p["samples"]
                        if s["operation"] not in ("initial_basis", "ordinary")
                    ),
                    "merge" if phase == "adapter" else "",
                ),
                period=p["period"],
                periodic_samples=p["periodic_samples"],
                periodic_increment_flops=p["periodic_increment_flops"],
                amortized_increment_flops=p["amortized_increment_flops"],
                mean_sample_flops=p["mean_sample_flops"],
                merges=p["merges"],
                merge_flops=p["merge_flops"],
                phase_flops=p["total"],
                total_flops=report["total_flops"],
                **{
                    f"sampled_alice_{op}_flops": sum(row[op] for row in refreshes)
                    if refreshes
                    else None
                    for op in ("eigh", "geqrf", "ormqr")
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tabulate ordinary, periodic and phase-specific costs from measured runs."
    )
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    writer = None
    for row in rows(args.root):
        if writer is None:
            writer = csv.DictWriter(
                sys.stdout, fieldnames=list(row), lineterminator="\n"
            )
            writer.writeheader()
        writer.writerow(row)
