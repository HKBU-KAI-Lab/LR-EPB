import argparse
import math
import os
from pathlib import Path
from types import SimpleNamespace

from .protocol import METHODS, SIZES, PROJECTIONS, architecture, recipe


DEFAULT_BATCH_SIZE = 8


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return n


def scalar(value):
    v = float(value)
    if not math.isfinite(v) or v < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return v


def scale(value):
    v = scalar(value)
    if v == 0:
        raise argparse.ArgumentTypeError("expected a positive number")
    return v


def probability(value):
    x = scalar(value)
    if x >= 1:
        raise argparse.ArgumentTypeError("expected a value in [0, 1)")
    return x


def add_optimizer_options(parser, *, training=True):
    group = parser.add_argument_group("Optimizer and method options")
    fields = []

    def option(name, kind, **kwargs):
        if not training and name in (
            "dense_steps",
            "cycle_length",
            "restart_warmup_steps",
        ):
            return
        flag = "--" + name.replace("_", "-")
        if kind is bool:
            group.add_argument(
                flag, action=argparse.BooleanOptionalAction, default=None, **kwargs
            )
        else:
            group.add_argument(flag, type=kind, **kwargs)
        fields.append(name)

    option("lr", scale, help="Peak learning rate (default 0.003)")
    option("beta1", probability, help="First moment coefficient (default 0.9)")
    option("beta2", probability, help="Second moment coefficient (default 0.95)")
    option("eps", scale, help="Optimizer epsilon (default 1e-6)")
    option("weight_decay", scalar)
    option(
        "grad_clipping",
        scalar,
        help="Global gradient norm limit, zero disables clipping",
    )
    option("rank", positive, help="Projection or factor rank (default 128)")
    option(
        "target_modules",
        str,
        nargs="+",
        choices=PROJECTIONS,
        help="Projection layers to transform",
    )
    option("projection_scale", scale, help="GaLore, GoLore, Fira or APOLLO")
    option("proj_type", str, choices=("std", "left", "right"))
    option("update_proj_gap", positive, help="Projection refresh interval")
    option("galore_use_nl", bool, help="GaLore norm limiter")
    option("disable_nl", bool, help="Disable the Fira or APOLLO norm limiter")
    option("apollo_proj", str, choices=("random", "svd"))
    option("apollo_scale_type", str, choices=("channel", "tensor"))
    option("apollo_scale_front", bool)
    option("alice_update_interval", positive)
    option("alice_leading_basis", nonnegative)
    option("alice_beta3", probability)
    option(
        "alice_adam_beta2", probability, help="Second moment for unprojected parameters"
    )
    option("alice_alpha_scale", scale)
    option("alice_alpha_c", scalar)
    option("alice_gamma", scale)
    option("alice_comp_beta", probability)
    option("sinkhorn_iters", positive)
    option("sink_lr_scale", scale)
    option("sinkgd_eps", scale, help="Sinkhorn normalization epsilon")
    option("exact_interval", positive, help="LORO exact update interval")
    option("merge_interval", positive, help="ReLoRA merge interval")
    option("dense_steps", nonnegative, help="ReLoRA dense warm start")
    option("sparse_ratio", scale, help="SLTrain fraction of nonzeros")
    option("random_subspace", bool, help="Freeze the first SLTrain factor")
    option("lora_alpha", scale)
    option(
        "lora_dropout",
        probability,
        help="Dropout on the factor input for Vanilla LR, LORO or ReLoRA",
    )
    option(
        "train_scaling", bool, help="Learn the scale for Vanilla LR, LORO or SLTrain"
    )
    option("init_type", str, choices=("kaiming", "xavier"), help="Vanilla LR or LORO")
    option("cola_only_lr_act", bool)
    option("cola_lr_act", str, choices=("silu", "gelu", "relu"))
    option(
        "cycle_length",
        nonnegative,
        help="Full-size restart interval, zero disables restarts",
    )
    option("restart_warmup_steps", nonnegative, help="Full-size, LORO or ReLoRA")
    return tuple(fields)


def optimizer_overrides(cli, fields):
    return {k: getattr(cli, k) for k in fields if getattr(cli, k) is not None}


def resolve_settings(size, method, budget, corpus, overrides):
    values = dict(overrides)
    take = values.pop
    a = SimpleNamespace(
        size=size,
        method=method,
        budget=budget,
        corpus=corpus,
        lr=take("lr", 0.003),
        beta1=take("beta1", 0.9),
        beta2=take("beta2", 0.95),
        eps=take("eps", 1e-6),
        weight_decay=take("weight_decay", 0.0),
        grad_clipping=take("grad_clipping", 0.0),
        cycle_length=0,
        restart_warmup_steps=0,
    )
    projected = method in ("galore", "golore", "fira", "apollo")
    factored = method in ("vanilla", "sltrain", "loro", "relora", "cola")
    if projected or factored or method == "alice":
        rank = take("rank", 128)
        width = architecture(size)["hidden_size"]
        if not 1 <= rank <= width:
            raise ValueError(f"--rank must be at most {width}")
        if method == "alice":
            a.alice_rank = rank
        else:
            a.rank = rank
            a.target_modules = list(take("target_modules", PROJECTIONS))
            if (
                not a.target_modules
                or len(set(a.target_modules)) != len(a.target_modules)
                or not set(a.target_modules) <= set(PROJECTIONS)
            ):
                raise ValueError(
                    "Select distinct projection names with --target-modules"
                )
    if projected:
        a.proj_type = take("proj_type", "std")
        a.update_proj_gap = take("update_proj_gap", 200)
        if method == "apollo":
            a.proj = take("apollo_proj", "random")
            a.scale_type = take("apollo_scale_type", "channel")
            a.apollo_scale = take("projection_scale", 1.0)
            a.scale_front = take("apollo_scale_front", False)
        else:
            a.galore_scale = take(
                "projection_scale", 1.0 if method == "golore" else 0.25
            )
        if method in ("fira", "apollo"):
            a.disable_nl = take("disable_nl", False)
        if method == "galore":
            a.galore_use_nl = take("galore_use_nl", False)
    if factored and method != "cola":
        a.train_scaling = take("train_scaling", False) if method != "relora" else False
        if a.train_scaling and "lora_alpha" in values:
            raise ValueError("--train-scaling and --lora-alpha cannot be combined")
        a.lora_alpha = take("lora_alpha", a.rank if method == "loro" else 32.0)
        a.lora_dropout = take("lora_dropout", 0.0) if method != "sltrain" else 0.0
        if method in ("loro", "vanilla"):
            a.init_type = take("init_type", "xavier" if method == "loro" else "kaiming")
    if method == "full":
        a.cycle_length = take("cycle_length", 500)
    elif method == "loro":
        a.cycle_length = take("exact_interval", 500)
    elif method == "relora":
        a.relora = a.cycle_length = take("merge_interval", 2000)
        a.relora_full_rank_steps = take("dense_steps", 0)
    elif method == "sinkgd":
        a.sinkhorn_iters = take("sinkhorn_iters", 5)
        a.sinkgd_sink_lr_scale = take("sink_lr_scale", 0.05)
        a.sinkgd_eps = take("sinkgd_eps", 1e-8)
    elif method == "sltrain":
        a.sp_ratio = take("sparse_ratio", 0.03)
        a.sp_type = "random"
        a.random_subspace = take("random_subspace", False)
        if not 0 < a.sp_ratio < 1:
            raise ValueError("--sparse-ratio must be between zero and one")
    elif method == "alice":
        a.alice_update_interval = take("alice_update_interval", 200)
        a.alice_leading_basis = take("alice_leading_basis", min(40, rank))
        k = a.alice_leading_basis
        if k > rank or (0 < k < rank and 2 * rank - k > width):
            raise ValueError("Alice leading basis is incompatible with this rank")
        a.alice_beta3 = take("alice_beta3", 0.999)
        a.alice_adam_beta2 = take("alice_adam_beta2", a.beta2)
        a.alice_alpha_scale = take("alice_alpha_scale", 0.3)
        a.alice_alpha_c = take("alice_alpha_c", 0.4)
        a.alice_gamma = take("alice_gamma", 1.01)
        a.alice_comp_beta = take("alice_comp_beta", 0.9)
    elif method == "cola":
        a.cola_lr_act = take("cola_lr_act", "silu")
        a.cola_only_lr_act = take("cola_only_lr_act", False)
    if method in ("full", "relora", "loro"):
        warm = 100 if method == "relora" else 5
        a.restart_warmup_steps = take(
            "restart_warmup_steps", warm if warm < a.cycle_length else 0
        )
        if a.restart_warmup_steps and a.restart_warmup_steps >= a.cycle_length:
            raise ValueError("Restart warmup must be shorter than the cycle")
    if values:
        flag = next(iter(values)).replace("_", "-")
        raise ValueError(f"--{flag} does not apply to {method}")
    a.seed = 42
    a.dtype = "bfloat16"
    a.max_length = 256
    a.profile_updates = 500
    a.eval_every = 1000
    a.eval_flops = 50 * 10**15
    a.save_every = 20000
    a.warmup_ratio = 0.1
    a.min_lr_ratio = 0.1
    a.world_size = 1
    a.total_batch_size = 512
    a.batch_size = DEFAULT_BATCH_SIZE
    a.gradient_accumulation = a.total_batch_size // a.batch_size
    a.num_training_steps = 10000 if budget == "tokens" else None
    a.warmup_steps = (
        int(a.warmup_ratio * a.num_training_steps) if budget == "tokens" else None
    )
    a.max_train_flops = 1000 * 10**15 if budget == "flops" else None
    return a


def layout(p, cli, a):
    launched = os.getenv("WORLD_SIZE")
    a.world_size = cli.world_size or int(launched or 1)
    if not cli.show and a.world_size != int(launched or 1):
        p.error(
            "--world-size must match the process count. Use torchrun for multiple GPUs"
        )
    if a.world_size < 1:
        p.error("Invalid process count")
    total, batch, accum = (
        cli.total_batch_size,
        cli.batch_size,
        cli.gradient_accumulation,
    )
    if accum is not None and total is None:
        batch = batch or a.batch_size
        total = a.world_size * batch * accum
    else:
        total = total or a.total_batch_size
        if batch is None:
            if accum is None:
                batch = math.gcd(a.batch_size, total // a.world_size)
            else:
                batch = total // (a.world_size * accum)
        if accum is None:
            accum = total // (a.world_size * batch)
    if min(batch, accum) < 1 or a.world_size * batch * accum != total:
        p.error(
            "world size x batch size x gradient accumulation must equal total batch size"
        )
    a.batch_size, a.gradient_accumulation, a.total_batch_size = batch, accum, total


def parse_training(argv=None):
    p = argparse.ArgumentParser(
        description="Train a language model or profile its updates."
    )
    p.add_argument("--size", choices=SIZES, default="60m")
    p.add_argument("--method", choices=METHODS, default="full")
    p.add_argument("--corpus", choices=("fineweb", "c4", "local"), default="fineweb")
    p.add_argument("--data", type=Path, help="Default: data/<corpus>")
    p.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer"))
    p.add_argument("--out", type=Path, default=Path("runs/train"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument(
        "--dtype",
        choices=("bfloat16", "float32"),
        help="Default: bfloat16 on CUDA, float32 on CPU",
    )
    p.add_argument("--show", action="store_true", help="Print settings and exit")
    p.add_argument(
        "--profile-only",
        action="store_true",
        help="Measure costs without saving a model",
    )
    g = p.add_argument_group("Workload")
    g.add_argument(
        "--world-size", type=positive, help="Inferred from torchrun, otherwise one"
    )
    g.add_argument(
        "--batch-size", type=positive, help="Sequences per device (default 8)"
    )
    g.add_argument("--gradient-accumulation", type=positive)
    g.add_argument(
        "--total-batch-size",
        type=positive,
        help="Global batch (default 512 unless accumulation is specified)",
    )
    g.add_argument("--max-length", type=positive)
    g.add_argument("--budget", choices=("tokens", "flops"))
    g.add_argument(
        "--steps",
        type=positive,
        help="Update limit for the token budget (default 10000)",
    )
    g.add_argument(
        "--target-pflops",
        type=scale,
        help="Cumulative compute budget (default 1000 PFLOPs in FLOP mode)",
    )
    g.add_argument(
        "--profile-updates",
        type=positive,
        help="Measured updates per phase (default 500)",
    )
    g.add_argument(
        "--eval-every",
        type=positive,
        help="Evaluation interval in token-budget updates",
    )
    g.add_argument(
        "--eval-pflops",
        type=scale,
        help="Evaluation interval in FLOP mode (default 50 PFLOPs)",
    )
    g.add_argument(
        "--save-every", type=nonnegative, help="Zero disables intermediate snapshots"
    )
    g.add_argument("--seed", type=nonnegative)
    g.add_argument("--warmup-ratio", type=probability)
    g.add_argument("--min-lr-ratio", type=scalar)
    fields = add_optimizer_options(p)
    cli = p.parse_args(argv)
    cli.data = cli.data or Path("data") / cli.corpus
    budget = cli.budget or ("flops" if cli.target_pflops is not None else "tokens")
    if (cli.steps and budget != "tokens") or (cli.target_pflops and budget != "flops"):
        p.error(
            "Use --steps with the token budget or --target-pflops with the FLOP budget"
        )
    if cli.eval_every and (budget != "tokens" or cli.profile_only):
        p.error("--eval-every applies only to token-budget training with evaluation")
    if cli.eval_pflops and (budget != "flops" or cli.profile_only):
        p.error("--eval-pflops applies only to FLOP-budget training with evaluation")
    try:
        a = recipe(
            cli.size, cli.method, budget, cli.corpus, **optimizer_overrides(cli, fields)
        )
    except ValueError as exc:
        p.error(str(exc))
    layout(p, cli, a)
    for key in (
        "seed",
        "max_length",
        "profile_updates",
        "eval_every",
        "save_every",
        "warmup_ratio",
        "min_lr_ratio",
    ):
        if getattr(cli, key) is not None:
            setattr(a, key, getattr(cli, key))
    if (
        a.seed >= 2**32
        or not 2 <= a.max_length <= architecture(a.size)["max_position_embeddings"]
    ):
        p.error("Check the 32-bit seed and sequence length against the model context")
    if a.min_lr_ratio > 1:
        p.error("--min-lr-ratio must be at most one")
    a.dtype = cli.dtype or ("float32" if cli.device == "cpu" else "bfloat16")
    if cli.device == "cpu" and a.dtype != "float32":
        p.error("CPU training uses float32")
    if budget == "tokens":
        a.num_training_steps = cli.steps or a.num_training_steps
        a.warmup_steps = int(a.warmup_ratio * a.num_training_steps)
        if a.warmup_steps == 0:
            a.warmup_ratio = 0.0
        if cli.profile_only and a.num_training_steps < a.profile_updates + getattr(
            a, "relora_full_rank_steps", 0
        ):
            p.error(
                "Set --profile-updates to fit within --steps after any dense warm start"
            )
    else:
        for flag, key in (
            ("target_pflops", "max_train_flops"),
            ("eval_pflops", "eval_flops"),
        ):
            number = getattr(cli, flag)
            if number is not None:
                count = number * 1e15
                if not math.isfinite(count) or count < 1:
                    p.error(f"Invalid --{flag.replace('_', '-')} value")
                setattr(a, key, int(count))
    a.profile_only = cli.profile_only
    return cli, a


def benchmark_settings(c):
    values = dict(c.get("options", {}))
    if "custom_rank" in c:
        values["rank"] = c["custom_rank"]
    a = recipe(c["size"], c["method"], systems=True, **values)
    if c["kind"] in ("serve", "decode"):
        return a
    if c.get("checkpoint") == "ac" and (
        set(getattr(a, "target_modules", ())) != set(PROJECTIONS)
        or getattr(a, "train_scaling", False)
        or getattr(a, "lora_dropout", 0)
    ):
        raise ValueError(
            "Structural checkpointing requires all projections, fixed scaling and no dropout"
        )
    a.max_length = c["length"]
    if c["kind"] == "memory":
        batch, accumulation = DEFAULT_BATCH_SIZE, 4
    else:
        batch = max(1, DEFAULT_BATCH_SIZE * 256 // a.max_length)
        accumulation = max(1, 128 // batch)
    a.batch_size = c.get("batch") or batch
    a.gradient_accumulation = c.get("accumulation") or accumulation
    a.total_batch_size = a.batch_size * a.gradient_accumulation
    return a


def optimizer_settings(a):
    fields = (
        "lr",
        "beta1",
        "beta2",
        "eps",
        "weight_decay",
        "grad_clipping",
        "rank",
        "target_modules",
        "lora_alpha",
        "train_scaling",
        "lora_dropout",
        "init_type",
        "cola_only_lr_act",
        "cola_lr_act",
        "galore_scale",
        "galore_use_nl",
        "proj_type",
        "update_proj_gap",
        "proj",
        "scale_type",
        "scale_front",
        "disable_nl",
        "apollo_scale",
        "relora_full_rank_steps",
        "relora",
        "cycle_length",
        "restart_warmup_steps",
        "sp_ratio",
        "random_subspace",
        "sinkhorn_iters",
        "sinkgd_sink_lr_scale",
        "sinkgd_eps",
    )
    return {
        key: value
        for key, value in vars(a).items()
        if key in fields or key.startswith("alice_")
    }
