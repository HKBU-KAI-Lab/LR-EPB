import math
from collections import Counter
from statistics import mean

import torch
from torch.utils.flop_counter import FlopCounterMode


def svd(a, *args, **kwargs):
    m, n = sorted(a[-2:], reverse=True)
    return math.prod(a[:-2]) * (4 * m * n * n - 4 * n**3 // 3)


def qr(a, *args, **kwargs):
    m, n = a[-2:]
    k = min(m, n)
    return math.prod(a[:-2]) * (2 * m * k * k - 2 * k**3 // 3)


def eigh(a, *args, **kwargs):
    return math.prod(a[:-2]) * 4 * a[-1] ** 3


def geqrf(a, *args, **kwargs):
    return qr(a)


def ormqr(a, tau, other, left=True, transpose=False, **kwargs):
    k = tau[-1]
    order, vectors = other[-2:] if left else other[-2:][::-1]
    return math.prod(other[:-2]) * 2 * vectors * k * (2 * order - k)


def solve(a, b, *args, **kwargs):
    n = a[-1]
    k = b[-1] if len(b) >= len(a) else 1
    return math.prod(a[:-2]) * (2 * n**3 // 3 + 2 * n * n * k)


def triangular(a, b, *args, **kwargs):
    return (
        math.prod(a[:-2]) * a[-1] ** 2 * (b[-1] if kwargs.get("left", True) else b[-2])
    )


DECOMPOSITIONS = {
    "svd": (svd, ("linalg_svd", "_linalg_svd")),
    "qr": (qr, ("linalg_qr",)),
    "solve": (solve, ("linalg_solve", "_linalg_solve_ex")),
    "eigh": (eigh, ("linalg_eigh", "_linalg_eigh")),
    "geqrf": (geqrf, ("geqrf",)),
    "ormqr": (ormqr, ("ormqr",)),
}
OP_NAMES = {
    alias: key for key, (_, aliases) in DECOMPOSITIONS.items() for alias in aliases
}
CORRECTION_FIELDS = (*DECOMPOSITIONS, "projector_scale")
ALICE_REFRESH_OPS = ("eigh", "geqrf", "ormqr")


def counter():
    formulas = {alias: DECOMPOSITIONS[key][0] for alias, key in OP_NAMES.items()}
    formulas["linalg_solve_triangular"] = triangular
    return FlopCounterMode(
        display=False,
        custom_mapping={
            getattr(torch.ops.aten, k): f
            for k, f in formulas.items()
            if hasattr(torch.ops.aten, k)
        },
    )


PROJECTIONS = ("galore", "golore", "fira", "apollo")


def period(a):
    if a.method in PROJECTIONS:
        return a.update_proj_gap
    if a.method == "alice":
        return a.alice_update_interval
    if a.method == "loro":
        return a.cycle_length
    if a.method == "relora":
        return a.relora
    return None


def event(a, update):
    k = period(a)
    if a.method == "relora":
        completed = update - 1
        if completed > a.relora_full_rank_steps and completed % k == 0:
            return "merge"
    elif a.method in PROJECTIONS and (update - 1) % k == 0:
        return "projection"
    elif a.method == "alice":
        if update == 1:
            return "initial_basis"
        if update % k == 0:
            return "basis"
    elif a.method == "loro" and update % k == 0:
        return "exact"
    return "ordinary"


def merge_cost(model):
    return sum(
        (2 * p.lora_A.out_features + 1) * p.weight.numel() for p in model.projections()
    )


def expected_ops(a, opt, operation):
    expected = Counter()
    for g in opt.param_groups:
        if operation == "exact" and g.get("is_loro"):
            for left, right in zip(g["params"][::2], g["params"][1::2], strict=True):
                if left.grad is None:
                    continue
                r, n = left.shape
                m = right.shape[0]
                if g.get("cola_layout"):
                    n, r = left.shape
                    m = right.shape[1]
                expected["qr"] += 2 * (qr((m, r)) + qr((n, r)))
                expected["solve"] += solve((r, r), (r, m)) + solve((r, r), (r, n))
                expected["svd"] += svd((2 * r, 2 * r))
        elif operation == "projection" and "rank" in g:
            for p in g["params"]:
                if p.grad is None:
                    continue
                m, n = p.shape
                r = g["rank"]
                side = g.get("proj_type", "std")
                dim = m if side == "left" else n if side == "right" else min(m, n)
                if a.method == "apollo" and a.proj == "random":
                    expected["projector_scale"] += dim * r
                elif a.method == "golore":
                    expected["svd"] += svd((dim, r))
                else:
                    expected["svd"] += svd((m, n))
        elif operation in ("basis", "initial_basis") and g.get("alice_apply"):
            initialized = getattr(opt, "basis_initializations", ())
            for p in g["params"]:
                if p.grad is None or p.ndim != 2:
                    continue
                if operation == "initial_basis" or p in initialized:
                    expected["svd"] += svd(p.shape)
                else:
                    m, r = p.shape[0], g["alice_rank"]
                    leading = g["alice_leading_basis"]
                    expected["qr"] += qr((m, r))
                    expected["eigh"] += eigh((r, r))
                    if 0 < leading < r:
                        expected["geqrf"] += geqrf((m, r))
                        expected["ormqr"] += ormqr((m, r), (r,), (m, r - leading))
    return expected


def decomposition_counts(counts):
    seen = Counter()
    for op, value in counts.items():
        name = str(op).removeprefix("aten.").split(".", 1)[0]
        if name in OP_NAMES:
            seen[OP_NAMES[name]] += value
    return seen


def missing_cost(expected, counts):
    return expected - decomposition_counts(counts)


def measured_cost(ctx, a, opt, update, device, distributed=False, *, alice_costs=None):
    op = event(a, update)
    corrections = Counter()
    if op not in ("ordinary", "merge"):
        counts = ctx.get_flop_counts()["Global"]
        corrections = missing_cost(expected_ops(a, opt, op), counts)
    fields = CORRECTION_FIELDS
    values = [ctx.get_total_flops(), *(corrections[k] for k in fields)]
    if op == "basis":
        seen = decomposition_counts(counts)
        values.extend(seen[k] + corrections[k] for k in ALICE_REFRESH_OPS)
    if distributed:
        totals = torch.tensor(values, dtype=torch.int64, device=device)
        torch.distributed.all_reduce(totals)
        values = totals.tolist()
    else:
        values = [v * a.world_size for v in values]
    if op == "basis" and alice_costs is not None:
        alice_costs.update(
            zip(ALICE_REFRESH_OPS, values[1 + len(fields) :], strict=True)
        )
    return values[0], {k: v for k, v in zip(fields, values[1:]) if v}


class Meter:
    def __init__(self, a=None, model=None):
        self.a = a
        self.window = a.profile_updates if a else 500
        if self.window <= 0:
            raise ValueError("FLOP profiling needs at least one update")
        self.warm = a.relora_full_rank_steps if a and a.method == "relora" else 0
        self.merge = (
            merge_cost(model) * a.world_size if a and a.method == "relora" else 0
        )
        self.phases = {}
        self.total = 0
        self.steps = 0
        self.eval_interval = a.eval_flops if a else 50 * 10**15
        self.next_eval = self.eval_interval

    def phase(self, step):
        if self.a and self.a.method == "relora":
            return "dense" if step <= self.warm else "adapter"
        return "training"

    def should_profile(self, step):
        start = self.warm if self.phase(step) == "adapter" else 0
        return step - start <= self.window

    def update(self, step, measured=None, corrections=None, *, alice_costs=None):
        if step != self.steps + 1:
            raise ValueError("Expected consecutive optimizer updates")
        name = self.phase(step)
        p = self.phases.setdefault(
            name, dict(updates=0, samples=[], measured_sum=0, merges=0)
        )
        op = event(self.a, step) if self.a else "ordinary"
        if measured is not None:
            if measured <= 0 or not self.should_profile(step):
                raise ValueError("Invalid FLOP measurement")
            corrections = corrections or {}
            value = measured + sum(corrections.values())
            p["samples"].append(
                dict(
                    update=step,
                    operation=op,
                    counter=measured,
                    corrections=corrections,
                    flops=value,
                )
            )
            if alice_costs:
                p["samples"][-1]["alice_refresh_flops"] = dict(alice_costs)
            p["measured_sum"] += value
        elif not p["samples"] or (self.a and self.should_profile(step)):
            raise ValueError("Missing FLOP measurement")
        p["updates"] += 1
        p["merges"] += int(op == "merge")
        p["total"] = (
            p["measured_sum"] * p["updates"] // len(p["samples"])
            + p["merges"] * self.merge
        )
        self.steps = step
        self.total = sum(x["total"] for x in self.phases.values())
        due = self.total >= self.next_eval
        if due:
            self.next_eval = (self.total // self.eval_interval + 1) * self.eval_interval
        return due

    def report(self):
        phases = {}
        for name, p in self.phases.items():
            rows = p["samples"]
            ordinary = [x["flops"] for x in rows if x["operation"] == "ordinary"]
            periodic = [
                x["flops"]
                for x in rows
                if x["operation"] not in ("ordinary", "initial_basis", "merge")
            ]
            k = period(self.a) if self.a and name != "dense" else None
            extra = mean(periodic) - mean(ordinary) if periodic and ordinary else None
            if name == "adapter":
                extra = self.merge
            phases[name] = dict(
                **p,
                period=k,
                ordinary_flops=mean(ordinary) if ordinary else None,
                periodic_samples=len(periodic),
                periodic_increment_flops=extra,
                amortized_increment_flops=extra / k
                if extra is not None and k
                else None,
                mean_sample_flops=p["measured_sum"] / len(rows),
                merge_flops=p["merges"] * self.merge,
            )
        return dict(
            profile_updates=self.window,
            updates=self.steps,
            total_flops=self.total,
            world_size=self.a.world_size if self.a else 1,
            phases=phases,
        )
